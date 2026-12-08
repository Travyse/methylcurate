__all__ = ["clock_retrieval_node", "clock_selection_review_node", "benchmarking_node", "summarize_benchmarking_results"]

import hashlib
import json
import os
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import pyaging as pya
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, interrupt
from pydantic import ValidationError
from scipy import stats

from ...contracts.clocks import (
    ClockSelectionSubmission,
    build_clock_selection_fields,
)
from ...contracts.common import ArtifactRef
from ...tools.clocks.clock_cache import resolve_clock_cache_dir
from ...tools.clocks.inference import (
    PACE_CLOCKS,
    compute_age_acceleration,
    compute_mae,
    compute_medae,
    compute_pearson_r,
    get_dataset_predictions,
    get_extraction_protocol,
    get_harmonized_control_label,
    get_metadata_dataframe,
    make_internal_clock_predictions,
)
from ...utils.helper import (
    PROJECT_ROOT,
    benchmarking_progress,
    check_step_completion,
    compute_sha256,
    consolidate_artifacts,
    get_accession_codes,
    load_metadata_aligned_methylation_data,
)
from ...utils.logging import setup_logger
from ..graphs.deps import Deps
from ..state.models import BenchmarkingSubgraphState


def _get_harmonized_metadata(accession_code: str, artifacts: list[ArtifactRef]) -> pd.DataFrame:
    target_dataframe_kinds = ["disease_harmonization_mapping", "tissue_harmonization_mapping"]
    target_json_kinds = ["sex_label_harmonization", "cell_type_label_guessing", "cell_type_label_harmonization"]
    dfs = []
    for kind in target_dataframe_kinds:
        artifact = next((a for a in artifacts if a.kind == kind and a.accession_code == accession_code), None)
        if artifact:
            df = pd.read_csv(artifact.path, index_col=0)
            dfs.append(df)
    for kind in target_json_kinds:
        artifact = next((a for a in artifacts if a.kind == kind and a.accession_code == accession_code), None)
        if artifact:
            with open(artifact.path) as f:
                mapping = json.load(f)
            for m in mapping["mappings"]:
                if m.get("target_label", None) is None:
                    pass
            df = pd.DataFrame(
                [
                    {
                        "original_label": m["source_label"],
                        "harmonized_label": m.get("target_label", m["source_label"]),
                        "harmonized_group_label": m.get("target_label", m["source_label"]),
                    }
                    for m in mapping["mappings"]
                ]
            )
            dfs.append(df)
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, axis=0, ignore_index=True)
    return df


def _get_harmonized_full_data_if_available(
    accession_code: str, metadata_df: pd.DataFrame, methylation_df: pd.DataFrame, artifacts: list[ArtifactRef]
) -> tuple[pd.DataFrame, list[str]]:
    harmonized_metadata = _get_harmonized_metadata(accession_code, artifacts)
    if harmonized_metadata.empty:
        merged = metadata_df.merge(methylation_df, left_index=True, right_index=True)
        return merged, merged.columns.tolist()
    individual_mapper = {}
    group_mapper = {}
    for _, row in harmonized_metadata.iterrows():
        individual_mapper[row["original_label"]] = row["harmonized_label"]
        group_mapper[row["original_label"]] = row["harmonized_group_label"]
    metadata_df["Disease_Group"] = metadata_df["Disease_Status"].map(group_mapper).fillna(metadata_df["Disease_Status"])
    metadata_df["Disease_Status"] = metadata_df["Disease_Status"].map(individual_mapper).fillna(metadata_df["Disease_Status"])
    metadata_df["Tissue_Group"] = metadata_df["Tissue"].map(group_mapper).fillna(metadata_df["Tissue"])
    metadata_df["Tissue"] = metadata_df["Tissue"].map(individual_mapper).fillna(metadata_df["Tissue"])
    metadata_df["Cell_Type"] = metadata_df["Cell_Type"].map(individual_mapper).fillna(metadata_df["Cell_Type"])
    metadata_df["Sex"] = metadata_df["Sex"].map(individual_mapper).fillna(metadata_df["Sex"])
    metadata_df["female"] = (metadata_df["Sex"] == "Female").astype(int)
    metadata_df.drop(columns=["Subject"], inplace=True, errors="ignore")
    metadata_columns = metadata_df.columns.tolist()
    return metadata_df.merge(methylation_df, left_index=True, right_index=True), metadata_columns


def _skip_clock_with_error(state: BenchmarkingSubgraphState, return_dict: dict[str, Any], clock: str, message: str) -> Command:
    """Drop an unavailable clock from the benchmarking run and surface a recoverable error.

    Removes the clock from config.clock_list so the clock retrieval router no
    longer schedules it, appends the message to the state errors, and returns
    the node update. This lets benchmarking continue with the remaining clocks
    instead of crashing the runner.

    Args:
        state: Current benchmarking subgraph state.
        return_dict: Node update dictionary under construction.
        clock: Name of the clock to drop.
        message: User-facing error message describing why the clock is unavailable.

    Returns:
        Command updating config, errors, and progress messages.
    """
    return_dict["config"]["clock_list"] = [c for c in state.config.clock_list if c.lower() != clock.lower()]
    return_dict["errors"] = [*state.errors, message]
    return_dict["messages"] = [benchmarking_progress(state)]
    return_dict["main_messages"] = [benchmarking_progress(state)]
    return Command(update=return_dict)


CLOCK_SELECTION_TITLE = "Aging Clock Selection"
CLOCK_SELECTION_DESCRIPTION = (
    "Select which aging clocks to benchmark on the curated datasets. Clocks mentioned "
    "in your request are pre-checked; adjust the selection and submit. At least one "
    "clock must be selected."
)
CLOCK_SELECTION_INTERRUPT_CONTENT = (
    "I am ready to run benchmarking on the dataset(s) below. Please select which "
    "aging clocks to run before processing begins. You can adjust the selection "
    "at any time before submitting."
)


def _build_clock_selection_review_id(state: BenchmarkingSubgraphState, accession_codes: list[str]) -> str:
    """Build a deterministic review card id stable across interrupt and resume.

    Args:
        state: The current state of the benchmarking subgraph.
        accession_codes: The accession codes covered by the review.

    Returns:
        A deterministic SHA-256 hash identifying the review card.
    """
    m = hashlib.sha256()
    m.update(state.run_id.encode("utf-8"))
    m.update(b"benchmarking")
    for accession_code in sorted(accession_codes):
        m.update(accession_code.encode("utf-8"))
    return m.hexdigest()


async def clock_selection_review_node(state: BenchmarkingSubgraphState, config: RunnableConfig) -> Command:
    """
    Pauses for human selection of the aging clocks before benchmarking runs.

    Builds a typed selection card with one checkbox per supported clock, pre-checked
    with the clocks named in the user request (if any), and interrupts so the user
    can adjust the selection. On resume, the submitted clock list is validated
    against the clock selection contract, written into the benchmarking config, and
    the workflow continues to clock retrieval.

    Args:
        state (BenchmarkingSubgraphState): The current state of the benchmarking subgraph
        config (RunnableConfig): The configuration for the runnable, carrying the deps

    Returns:
        Command: A Command object containing the updates to the state after the review.
    """
    accession_codes = get_accession_codes(state)
    if check_step_completion("review_clocks", state.datasets, accession_codes):
        return Command(update={})
    running_accession_codes = sorted(
        [
            accession_code
            for accession_code in accession_codes
            if state.datasets[accession_code].steps["review_clocks"].status in {"running", "not_started"}
        ]
    )
    if not running_accession_codes:
        return Command(update={})

    return_dict = {
        "config": state.config.model_dump(),
        "datasets": {accession_code: state.datasets[accession_code].model_dump() for accession_code in running_accession_codes},
    }

    fields = build_clock_selection_fields(state.config.clock_list)
    review_id = _build_clock_selection_review_id(state, running_accession_codes)
    payload = {
        "id": review_id,
        "title": CLOCK_SELECTION_TITLE,
        "description": CLOCK_SELECTION_DESCRIPTION,
        "fields": [field.model_dump() for field in fields],
        "actions": [{"id": "submit", "label": "Run selected clocks"}],
    }
    tool_message = ToolMessage(
        id=review_id,
        content=CLOCK_SELECTION_INTERRUPT_CONTENT,
        tool_call_id=review_id,
        artifact=payload,
        additional_kwargs={
            "name": "clockSelection",
            "created_at": datetime.now(UTC).isoformat(),
        },
    )

    deps: Deps | None = config["configurable"].get("deps")  # type: ignore[assignment]
    if deps is not None and deps.provenance is not None:
        prov = deps.get_provenance(config["configurable"].get("thread_id", ""))
        if prov is not None:
            for accession_code in running_accession_codes:
                prov.emit_clock_selection_requested(
                    accession_code=accession_code,
                    num_clocks=len(fields),
                    step="review_clocks",
                )

    selection = interrupt(tool_message.model_dump())
    attempts = 0
    while True:
        try:
            submission_data = selection.get("data", {}) if isinstance(selection, dict) else {}
            submission = ClockSelectionSubmission.model_validate(submission_data)
            break
        except (ValidationError, ValueError):
            attempts += 1
            if attempts >= 3:
                raise
            selection = interrupt(tool_message.model_dump())

    selected_clocks = list(submission.clocks)
    return_dict["config"]["clock_list"] = selected_clocks
    for accession_code in running_accession_codes:
        return_dict["datasets"][accession_code]["steps"]["review_clocks"]["status"] = "completed"
        return_dict["datasets"][accession_code]["steps"]["retrieve_clocks"]["status"] = "running"

    if deps is not None and deps.provenance is not None:
        prov = deps.get_provenance(config["configurable"].get("thread_id", ""))
        if prov is not None:
            for accession_code in running_accession_codes:
                prov.emit_clock_selection_applied(
                    accession_code=accession_code,
                    clocks=selected_clocks,
                    step="review_clocks",
                )

    return Command(update=return_dict)


def clock_retrieval_node(state: BenchmarkingSubgraphState, config: RunnableConfig) -> Command:
    return_dict = {"config": state.config.model_dump()}
    artifacts = []
    clock_dir = resolve_clock_cache_dir(os.path.join(state.config.output_root, "clocks"))
    pyalogger = pya.logger.LoggerManager.gen_logger("predict_age")
    logger = setup_logger(os.path.join(os.path.dirname(state.config.output_root), "logs"), "clock_retrieval_node", "clock_retrieval.log")
    logger.info("Starting clock retrieval node...")
    logger.info(f"Current clock_dir: {clock_dir}")
    clocks = sorted(state.config.clock_list)
    clocks_to_retrieve = [
        clock
        for clock in clocks
        if not any(
            a
            for a in state.config.artifacts
            if a.kind == "clock" and (a.path.endswith(f"{clock.lower()}.pt") or a.path.endswith(f"{clock.lower()}_model.pkl"))
        )
    ]
    if not clocks_to_retrieve:
        return Command(update={})
    logger.info(f"Clocks to retrieve: {clocks_to_retrieve}")

    clock = clocks_to_retrieve[0]
    logger.info(f"Retrieving clock: {clock}")
    if clock.lower() in {"corticalage", "pcbrainage"}:
        model_dir = os.path.join(str(PROJECT_ROOT), "data")
        model_path = os.path.join(model_dir, f"{clock.lower()}_model.pkl")
        if not os.path.isfile(model_path):
            message = (
                f"Model file for clock {clock} was not found at {model_path}. "
                "Build the missing clock models by running scripts/build_clock_models.py from the repository root."
            )
            logger.error(message)
            return _skip_clock_with_error(state, return_dict, clock, message)
        logger.info(f"Looking for {clock.lower()} in {model_dir}")
        artifacts.append(
            ArtifactRef.model_validate(
                {
                    "path": model_path,
                    "kind": "clock",
                    "accession_code": None,
                    "sha256": compute_sha256(model_path, is_path=True),
                    "bytes": os.path.getsize(model_path),
                    "created_at": datetime.now(UTC).isoformat(),
                }
            )
        )
        return_dict["config"]["artifacts"] = consolidate_artifacts(state.config.artifacts, artifacts)
        deps_init = config["configurable"].get("deps")
        if deps_init is not None and getattr(deps_init, "provenance", None) is not None:
            provenance = deps_init.get_provenance(config["configurable"]["thread_id"])
            if provenance is not None:
                for art in artifacts:
                    provenance.emit_artifact_written(
                        artifact_kind=art.kind,
                        artifact_path=art.path,
                        artifact_sha256=art.sha256,
                        artifact_bytes=art.bytes,
                        accession_code=art.accession_code,
                        step="clock_retrieval",
                    )
        return_dict["messages"] = [benchmarking_progress(state)]
        return_dict["main_messages"] = [benchmarking_progress(state)]
        return Command(update=return_dict)
    try:
        pya.predict._pred_utils.load_clock(clock.lower(), "cpu", clock_dir, pyalogger, indent_level=2)  # type: ignore
        artifacts.append(
            ArtifactRef.model_validate(
                {
                    "path": os.path.join(clock_dir, f"{clock.lower()}.pt"),
                    "kind": "clock",
                    "accession_code": None,
                    "sha256": compute_sha256(os.path.join(clock_dir, f"{clock.lower()}.pt"), is_path=True),
                    "bytes": os.path.getsize(os.path.join(clock_dir, f"{clock.lower()}.pt")),
                    "created_at": datetime.now(UTC).isoformat(),
                }
            )
        )
    except Exception as e:
        message = f"Clock {clock} could not be retrieved and will be skipped for this run: {e}"
        logger.error(message)
        return _skip_clock_with_error(state, return_dict, clock, message)

    if artifacts:
        return_dict["config"]["artifacts"] = consolidate_artifacts(state.config.artifacts, artifacts)
        deps_init = config["configurable"].get("deps")
        if deps_init is not None and getattr(deps_init, "provenance", None) is not None:
            provenance = deps_init.get_provenance(config["configurable"]["thread_id"])
            if provenance is not None:
                for art in artifacts:
                    provenance.emit_artifact_written(
                        artifact_kind=art.kind,
                        artifact_path=art.path,
                        artifact_sha256=art.sha256,
                        artifact_bytes=art.bytes,
                        accession_code=art.accession_code,
                        step="clock_retrieval",
                    )
    return_dict["messages"] = [benchmarking_progress(state)]
    return_dict["main_messages"] = [benchmarking_progress(state)]
    return Command(update=return_dict)


def benchmarking_node(state: BenchmarkingSubgraphState, config: RunnableConfig) -> Command:
    accession_codes = get_accession_codes(state)
    running_accession_codes = sorted(
        [
            accession_code
            for accession_code in accession_codes
            if state.datasets[accession_code].steps["make_predictions"].status in {"running", "not_started"}
        ]
    )
    if not running_accession_codes:
        return Command(update={})

    accession_code = running_accession_codes[0]
    output_dir = os.path.join(state.config.output_root, accession_code)
    logger = setup_logger(
        os.path.join(os.path.dirname(state.config.output_root), "logs"),
        f"{accession_code}_benchmark",
        f"{accession_code}_benchmark.log",
    )
    os.makedirs(output_dir, exist_ok=True)
    return_dict = {
        "config": state.config.model_dump(),
        "datasets": {accession_code: state.datasets[accession_code].model_dump()},
    }
    methylation_metadata_col = ["Subject"]
    clock_list = state.config.clock_list
    internal_clock_list = [x.lower() for x in clock_list if x.lower() in {"corticalage", "pcbrainage"}]
    clock_list = [x for x in clock_list if x not in internal_clock_list]

    try:
        metadata_df = get_metadata_dataframe(accession_code, state.config.artifacts)
        logger.info(f"\nMetadata data:\n {metadata_df.head().to_markdown(index=False)}")
        methylation_df = load_metadata_aligned_methylation_data(
            accession_code, state.config.artifacts, methylation_data_type="postqc_methylation_data"
        )
        logger.info(f"\nMethylation data:\n {methylation_df[methylation_df.columns.tolist()[:20]].head().to_markdown(index=True)}")
    except Exception as e:
        logger.error(f"Error loading data for accession code {accession_code}: {e}")
        return_dict["datasets"][accession_code]["steps"]["make_predictions"]["status"] = "failed"
        return Command(update=return_dict)
    if methylation_df.empty:
        logger.error(f"No methylation data found for accession code {accession_code}. Skipping benchmarking for this dataset.")
        return_dict["datasets"][accession_code]["steps"]["make_predictions"]["status"] = "failed"
        return Command(update=return_dict)
    cpg_columns = [col for col in methylation_df.columns if col.startswith("cg")]
    if not cpg_columns:
        logger.error(f"No CpG columns found in methylation data for accession code {accession_code}. Skipping benchmarking for this dataset.")
        return_dict["datasets"][accession_code]["steps"]["make_predictions"]["status"] = "failed"
        return Command(update=return_dict)
    if "Subject" not in methylation_df.columns.tolist():
        methylation_metadata_col = []
    full_data, metadata_columns = _get_harmonized_full_data_if_available(accession_code, metadata_df, methylation_df, state.config.artifacts)

    if full_data["Sex"].isnull().any():
        if set([x.lower() for x in clock_list]).intersection({"grimage", "grimage2", "pcgrimage"}):
            clock_list = [x for x in clock_list if x.lower() not in {"grimage", "grimage2", "pcgrimage"}]
        full_data.drop(columns=["Sex", "female"], inplace=True, errors="ignore")

    logger.info(f"\nDataset after merging metadata and methylation data: {full_data[full_data.columns.tolist()[:30]].head().to_markdown(index=True)}")
    adata = pya.pp.df_to_adata(full_data, metadata_cols=metadata_columns + methylation_metadata_col, imputer_strategy="knn", verbose=False)
    clock_dir = resolve_clock_cache_dir(os.path.join(state.config.output_root, "clocks"))
    pya.pred.predict_age(adata, clock_list, dir=clock_dir, verbose=False)  # type: ignore
    if internal_clock_list:
        internal_clock_predictions = make_internal_clock_predictions(
            full_data,
            internal_clock_list,
            metadata_cols=metadata_columns + methylation_metadata_col,
            imputer_strategy="knn",
        )
        adata.obs = adata.obs.merge(  # type: ignore
            internal_clock_predictions, on=metadata_columns + methylation_metadata_col, how="left"
        )
    adata = compute_age_acceleration(adata, state.config.clock_list)

    prediction_output_path = os.path.join(output_dir, "predictions.csv")
    adata.obs.to_csv(prediction_output_path, index=True)
    artifact = ArtifactRef.model_validate(
        {
            "path": prediction_output_path,
            "kind": "dataset_benchmark",
            "accession_code": accession_code,
            "sha256": compute_sha256(prediction_output_path, is_path=True),
            "bytes": os.path.getsize(prediction_output_path),
            "created_at": datetime.now(UTC).isoformat(),
        }
    )
    return_dict["config"]["artifacts"] = consolidate_artifacts(state.config.artifacts, [artifact])
    deps_init = config["configurable"].get("deps")
    if deps_init is not None and getattr(deps_init, "provenance", None) is not None:
        provenance = deps_init.get_provenance(config["configurable"]["thread_id"])
        if provenance is not None:
            provenance.emit_artifact_written(
                artifact_kind=artifact.kind,
                artifact_path=artifact.path,
                artifact_sha256=artifact.sha256,
                artifact_bytes=artifact.bytes,
                accession_code=artifact.accession_code,
                step="make_predictions",
            )
    return_dict["datasets"][accession_code]["steps"]["make_predictions"]["status"] = "completed"
    return_dict["messages"] = [benchmarking_progress(state)]
    return_dict["main_messages"] = [benchmarking_progress(state)]
    return Command(update=return_dict)


def summarize_benchmarking_results(state: BenchmarkingSubgraphState, config: RunnableConfig) -> Command:
    logger = setup_logger(os.path.join(os.path.dirname(state.config.output_root), "logs"), "overall_benchmark_summary", "benchmark_summary.log")
    accession_codes = sorted([x for x in state.datasets if state.datasets[x].steps["make_predictions"].status == "completed"])

    payload = {
        "id": "benchmark-summary",
        "rowIdKey": "accession_code",
        "columns": [
            {
                "key": "accession_code",
                "label": "Accession Code",
                "priority": "primary",
                "align": "left",
            },
            {
                "key": "clock",
                "label": "Clock",
                "priority": "primary",
                "align": "left",
            },
            {
                "key": "medae",
                "label": "Median Absolute Error",
                "priority": "primary",
                "align": "right",
                "format": {"kind": "number", "decimals": 2},
            },
            {
                "key": "mae",
                "label": "Mean Absolute Error",
                "priority": "primary",
                "align": "right",
                "format": {"kind": "number", "decimals": 2},
            },
            {
                "key": "pearson_r",
                "label": "Pearson R",
                "priority": "primary",
                "align": "right",
                "format": {"kind": "number", "decimals": 2},
            },
        ],
        "rows": [],
    }

    all_healthy_predictions = []
    skipped_datasets = []

    for accession_code in accession_codes:
        try:
            prediction_df = get_dataset_predictions(accession_code, state.config.artifacts)
            extraction_protocol = get_extraction_protocol(accession_code, state.config.artifacts)
        except Exception as e:
            logger.warning(f"Skipping dataset {accession_code} in summary: {e}")
            continue

        control_label = get_harmonized_control_label(accession_code, state.config.artifacts, extraction_protocol)
        healthy_subset = prediction_df[prediction_df["Disease_Status"] == control_label].copy()
        if not healthy_subset.empty:
            all_healthy_predictions.append(healthy_subset)

        mae_df = compute_mae(prediction_df, extraction_protocol, clocks=state.config.clock_list, control_label=control_label)
        medae_df = compute_medae(prediction_df, extraction_protocol, clocks=state.config.clock_list, control_label=control_label)
        pearson_r_df = compute_pearson_r(prediction_df, extraction_protocol, clocks=state.config.clock_list, control_label=control_label)

        if mae_df.empty or medae_df.empty or pearson_r_df.empty:
            message = (
                f"Skipped dataset {accession_code} in the benchmark summary: no clock had at least two "
                f"healthy control samples with valid predictions (control label {control_label!r})."
            )
            logger.warning(message)
            skipped_datasets.append(message)
            continue

        merged = mae_df.merge(medae_df, on=["Accession_Code", "Clock"]).merge(pearson_r_df, on=["Accession_Code", "Clock"])
        for _, row in merged.iterrows():
            payload["rows"].append(
                {
                    "accession_code": accession_code,
                    "clock": row["Clock"],
                    "medae": row["MedAE_score"],
                    "mae": row["MAE_score"],
                    "pearson_r": row["Pearson_R_score"],
                }
            )

    if all_healthy_predictions:
        pooled = pd.concat(all_healthy_predictions, ignore_index=True)
        overall_rows = []
        for clock in state.config.clock_list:
            if clock.lower() in PACE_CLOCKS:
                continue
            pred_col = clock.lower()
            if pred_col not in pooled.columns:
                continue
            subset = pooled.dropna(subset=[pred_col, "age"])
            if len(subset) < 2:
                continue
            errors = abs(subset[pred_col] - subset["age"])
            overall_rows.append(
                {
                    "accession_code": "Overall",
                    "clock": clock,
                    "medae": errors.median(),
                    "mae": errors.mean(),
                    "pearson_r": stats.pearsonr(subset[pred_col], subset["age"])[0],
                }
            )
        payload["rows"] = overall_rows + payload["rows"]

    def _create_hash(accession_codes: list[str], identifier: str):
        m = hashlib.sha256()
        for accession_code in sorted(accession_codes):
            m.update(accession_code.encode("utf-8"))
        m.update(b"Benchmarking")
        m.update(identifier.encode("utf-8"))
        return m.hexdigest()

    message_text = (
        f"We benchmarked {len(state.config.clock_list)} clocks on {len(accession_codes)} datasets from GEO. Here is a summary of their performance:"
    )
    if skipped_datasets:
        message_text += (
            f" {len(skipped_datasets)} dataset(s) were skipped because no clock had enough healthy control samples with valid predictions."
        )
    payload["message"] = message_text
    payload_hash = _create_hash(accession_codes, "benchmark_summary")
    message = ToolMessage(
        id=payload_hash,
        content=message_text,
        tool_call_id=payload_hash,
        artifact=payload,
        additional_kwargs={
            "name": "geoDatasetSummary",
            "created_at": datetime.now(UTC).isoformat(),
        },
    )

    progress_update = benchmarking_progress(state)
    logger.info(f"\nFinal progress update message: {json.dumps(progress_update.model_dump(), indent=4)}\n")

    return_dict: dict[str, Any] = {
        "main_messages": [message, progress_update],
        "messages": [message, progress_update],
    }
    if skipped_datasets:
        return_dict["warnings"] = [*state.warnings, *skipped_datasets]
    return Command(update=return_dict)
