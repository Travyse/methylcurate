__all__ = ["quality_control_node", "quality_control_review_node"]

import hashlib
import os
from datetime import UTC, datetime

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from ...contracts.qc import (
    CpGLevelQCInput,
    DNAmQCInput,
    InterarrayCorrelationQCInput,
    PreprocessDataInput,
    QCReviewSubmission,
    SampleLevelQCInput,
    build_qc_review_fields,
)
from ...tools.qc.data_type_conversion import detect_data_type
from ...tools.qc.workflow import run_all_qc
from ...utils.helper import (
    ProbeColumnValidationError,
    check_step_completion,
    consolidate_artifacts,
    get_accession_codes,
    inspect_feather_columns,
    load_metadata_aligned_methylation_data,
    qc_progress,
    read_feather,
    validate_methylation_probe_columns,
)
from ...utils.logging import setup_logger
from ..graphs.deps import Deps
from ..state.models import QualityControlSubgraphState


def _get_data_conversion_input_or_default(accession_code: str, state: QualityControlSubgraphState) -> PreprocessDataInput:
    if state.data_conversion_input is not None:
        return state.data_conversion_input

    relevant_artifacts = [
        artifact for artifact in state.config.artifacts if artifact.accession_code == accession_code and artifact.kind == "preqc_methylation_data"
    ]
    geo_data_path = (
        next((artifact.path for artifact in relevant_artifacts if "cache" not in artifact.path), None)
        if len(relevant_artifacts) > 1
        else relevant_artifacts[0].path
        if relevant_artifacts
        else None
    )
    if geo_data_path is None:
        raise ValueError(f"Missing preqc_methylation_data artifact for accession {accession_code}")

    data_df = read_feather(geo_data_path, index_name="subject_id")
    detected_type = detect_data_type(data_df)
    to_type = "beta"

    return PreprocessDataInput(from_type=detected_type, to_type=to_type)  # type: ignore


def _get_dnam_qc_input_or_default(state: QualityControlSubgraphState) -> DNAmQCInput:
    if state.dnam_qc_input is not None:
        return state.dnam_qc_input
    return DNAmQCInput()


def _get_cpg_level_qc_input_or_default(state: QualityControlSubgraphState) -> CpGLevelQCInput:
    if state.cpg_level_qc_input is not None:
        return state.cpg_level_qc_input
    return CpGLevelQCInput()


def _get_sample_level_qc_input_or_default(state: QualityControlSubgraphState) -> SampleLevelQCInput:
    if state.sample_level_qc_input is not None:
        return state.sample_level_qc_input
    return SampleLevelQCInput()


def _get_interarray_correlation_qc_input_or_default(state: QualityControlSubgraphState) -> InterarrayCorrelationQCInput:
    if state.interarray_correlation_qc_input is not None:
        return state.interarray_correlation_qc_input
    return InterarrayCorrelationQCInput()


QC_REVIEW_TITLE = "Quality Control Parameter Review"
QC_REVIEW_DESCRIPTION = (
    "Review the QC thresholds before quality control runs. Values are pre-filled from "
    "your QC configuration; adjust any threshold or submit them as-is."
)
QC_REVIEW_INTERRUPT_CONTENT = (
    "I am ready to run quality control on the dataset(s) below. Please review the "
    "QC parameters before processing begins. You can accept the pre-filled values "
    "or provide your own."
)


def _build_qc_review_id(state: QualityControlSubgraphState, accession_codes: list[str]) -> str:
    """Build a deterministic review card id stable across interrupt and resume.

    Args:
        state: The current state of the quality control subgraph.
        accession_codes: The accession codes covered by the review.

    Returns:
        A deterministic SHA-256 hash identifying the review card.
    """
    m = hashlib.sha256()
    m.update(state.run_id.encode("utf-8"))
    m.update(b"quality_control")
    for accession_code in sorted(accession_codes):
        m.update(accession_code.encode("utf-8"))
    return m.hexdigest()


def _apply_qc_review_values(state: QualityControlSubgraphState, submission: QCReviewSubmission) -> tuple:
    """Merge the reviewed threshold values into the QC input contracts.

    Existing input contracts (e.g. imputation settings from the QC configuration)
    are preserved; only the reviewed thresholds are overwritten.

    Args:
        state: The current state of the quality control subgraph.
        submission: The validated human review submission.

    Returns:
        A tuple of the updated (dnam, sample_level, cpg_level, interarray) QC inputs.
    """
    values_by_key = {value.key: value.value for value in submission.values}
    dnam_qc_input = (state.dnam_qc_input or DNAmQCInput()).model_copy(update={"dnam_cutoff": values_by_key["dnam_cutoff"]})
    sample_level_qc_input = (state.sample_level_qc_input or SampleLevelQCInput()).model_copy(
        update={"missing_cutoff": values_by_key["sample_level_missing_cutoff"]}
    )
    cpg_level_qc_input = (state.cpg_level_qc_input or CpGLevelQCInput()).model_copy(
        update={"missing_cutoff": values_by_key["cpg_level_missing_cutoff"]}
    )
    interarray_correlation_qc_input = (state.interarray_correlation_qc_input or InterarrayCorrelationQCInput()).model_copy(
        update={"correlation_cutoff": values_by_key["correlation_cutoff"]}
    )
    return dnam_qc_input, sample_level_qc_input, cpg_level_qc_input, interarray_correlation_qc_input


async def quality_control_review_node(state: QualityControlSubgraphState, config: RunnableConfig) -> Command:
    """
    Pauses for human review of the QC parameters before quality control runs.

    Builds a typed review card with one numeric field per QC threshold, pre-filled
    with defaults resolved from the QC configuration (or built-in defaults), and
    interrupts so the user can accept or adjust the values. On resume, the
    submitted values are validated against the QC review contract, merged into
    the QC input contracts in state, and the workflow continues to quality control
    execution.

    Args:
        state (QualityControlSubgraphState): The current state of the quality control subgraph
        config (RunnableConfig): The configuration for the runnable, carrying the deps

    Returns:
        Command: A Command object containing the updates to the state after the review.
    """
    accession_codes = get_accession_codes(state)
    if check_step_completion("review_quality_control", state.datasets, accession_codes):
        return Command(update={})
    running_accession_codes = sorted(
        [
            accession_code
            for accession_code in accession_codes
            if state.datasets[accession_code].steps["review_quality_control"].status in {"running", "not_started"}
        ]
    )
    if not running_accession_codes:
        return Command(update={})

    return_dict = {
        "config": state.config.model_dump(),
        "datasets": {accession_code: state.datasets[accession_code].model_dump() for accession_code in running_accession_codes},
    }

    dnam_qc_input = _get_dnam_qc_input_or_default(state)
    sample_level_qc_input = _get_sample_level_qc_input_or_default(state)
    cpg_level_qc_input = _get_cpg_level_qc_input_or_default(state)
    interarray_correlation_qc_input = _get_interarray_correlation_qc_input_or_default(state)
    fields = build_qc_review_fields(
        dnam_cutoff=dnam_qc_input.dnam_cutoff,
        sample_level_missing_cutoff=sample_level_qc_input.missing_cutoff,
        cpg_level_missing_cutoff=cpg_level_qc_input.missing_cutoff,
        correlation_cutoff=interarray_correlation_qc_input.correlation_cutoff,
    )

    review_id = _build_qc_review_id(state, running_accession_codes)
    payload = {
        "id": review_id,
        "title": QC_REVIEW_TITLE,
        "description": QC_REVIEW_DESCRIPTION,
        "fields": [field.model_dump() for field in fields],
        "actions": [{"id": "submit", "label": "Submit QC parameters"}],
    }
    tool_message = ToolMessage(
        id=review_id,
        content=QC_REVIEW_INTERRUPT_CONTENT,
        tool_call_id=review_id,
        artifact=payload,
        additional_kwargs={
            "name": "qcReview",
            "created_at": datetime.now(UTC).isoformat(),
        },
    )

    deps: Deps | None = config["configurable"].get("deps")  # type: ignore[assignment]
    if deps is not None and deps.provenance is not None:
        prov = deps.get_provenance(config["configurable"].get("thread_id", ""))
        if prov is not None:
            for accession_code in running_accession_codes:
                prov.emit_qc_review_requested(
                    accession_code=accession_code,
                    num_fields=len(fields),
                    step="review_quality_control",
                )

    selection = interrupt(tool_message.model_dump())
    attempts = 0
    while True:
        try:
            submission_data = selection.get("data", {}) if isinstance(selection, dict) else {}
            submission = QCReviewSubmission.model_validate(submission_data)
            break
        except (ValidationError, ValueError):
            attempts += 1
            if attempts >= 3:
                raise
            selection = interrupt(tool_message.model_dump())

    dnam_qc_input, sample_level_qc_input, cpg_level_qc_input, interarray_correlation_qc_input = _apply_qc_review_values(state, submission)
    values_by_key: dict[str, float] = {value.key: value.value for value in submission.values}
    return_dict["dnam_qc_input"] = dnam_qc_input
    return_dict["sample_level_qc_input"] = sample_level_qc_input
    return_dict["cpg_level_qc_input"] = cpg_level_qc_input
    return_dict["interarray_correlation_qc_input"] = interarray_correlation_qc_input
    return_dict["_current_step"] = "review_quality_control"
    for accession_code in running_accession_codes:
        return_dict["datasets"][accession_code]["steps"]["review_quality_control"]["status"] = "completed"
        return_dict["datasets"][accession_code]["steps"]["quality_control"]["status"] = "running"

    if deps is not None and deps.provenance is not None:
        prov = deps.get_provenance(config["configurable"].get("thread_id", ""))
        if prov is not None:
            for accession_code in running_accession_codes:
                prov.emit_qc_parameters_applied(
                    accession_code=accession_code,
                    parameters=values_by_key,
                    step="review_quality_control",
                )

    return Command(update=return_dict)


def quality_control_node(state: QualityControlSubgraphState, config: RunnableConfig) -> Command:
    """
    Executes the quality control process for the datasets in the given state and configuration. The function first checks if the quality control step has already been completed for all datasets in the state. If it has, it returns a Command with an update that includes messages to update the QC progress tracker. If not, it identifies the accession codes for which the quality control step is still running or not started, and retrieves the relevant artifacts for one of those accession codes. If the necessary preqc_methylation_data artifact is missing, it updates the state to mark the quality control step as failed for that accession code and returns a Command with the updated state. If the artifact is available, it calls the run_all_qc function to perform quality control on the dataset, updates the state with the results, and returns a Command with the updated state and progress messages.

    Args:
        state (QualityControlSubgraphState): The current state of the quality control subgraph, which may contain information about the datasets, their quality control status, and any relevant artifacts
        config (RunnableConfig): The configuration for the runnable, which may include parameters for the quality control process

    Returns:
        Command: A Command object containing the updates to the state after performing quality control, including any
    """
    accession_codes = get_accession_codes(state)
    running_accession_codes = sorted(
        [
            accession_code
            for accession_code in accession_codes
            if state.datasets[accession_code].steps["quality_control"].status in {"running", "not_started"}
        ]
    )
    if not running_accession_codes:
        return Command(update={})

    accession_code = running_accession_codes[0]
    logger = setup_logger(os.path.join(os.path.dirname(state.config.output_root), "logs"), f"{accession_code}_tasks", f"{accession_code}_tasks.log")
    return_dict = {
        "config": state.config.model_dump(),
        "datasets": {accession_code: state.datasets[accession_code].model_dump()},
    }

    dataset_state = state.datasets[accession_code]
    relevant_artifacts = [
        artifact for artifact in state.config.artifacts if artifact.accession_code == accession_code and artifact.kind == "preqc_methylation_data"
    ]
    geo_data_path = (
        next((artifact.path for artifact in relevant_artifacts if "cache" not in artifact.path), None)
        if len(relevant_artifacts) > 1
        else relevant_artifacts[0].path
        if relevant_artifacts
        else None
    )

    logger.info(f"\nQC Node: Processing accession code {accession_code} with data at {geo_data_path}")
    if geo_data_path is None:
        logger.info(f"Error: Missing preqc_methylation_data artifact for accession {accession_code}")
        state.errors.append(f"Missing preqc_methylation_data artifact for accession {accession_code}")
        return_dict["datasets"][accession_code]["steps"]["quality_control"]["status"] = "failed"
        return Command(update=return_dict)

    # Pre-flight: inspect the matrix schema (no data load) and refuse
    # matrices whose columns do not look like Illumina probe IDs, so a
    # malformed upstream artifact fails loudly instead of exhausting
    # memory during the full load.
    try:
        preqc_probe_columns = [c for c in inspect_feather_columns(geo_data_path) if c != "subject_id"]
        validate_methylation_probe_columns(preqc_probe_columns)
    except ProbeColumnValidationError as e:
        logger.info(f"Error: Pre-QC matrix validation failed for accession {accession_code}: {e}")
        return_dict["errors"] = [*state.errors, f"Pre-QC matrix validation failed for accession {accession_code}: {e}"]
        return_dict["datasets"][accession_code]["steps"]["quality_control"]["status"] = "failed"
        deps_init = config["configurable"].get("deps")
        if deps_init is not None and getattr(deps_init, "provenance", None) is not None:
            provenance = deps_init.get_provenance(config["configurable"]["thread_id"])
            if provenance is not None:
                provenance.emit_error_raised(
                    error_type="ProbeColumnValidationError",
                    error_message=str(e)[:500],
                    accession_code=accession_code,
                    step="quality_control",
                )
        return Command(update=return_dict)

    qc_results = run_all_qc(
        accession_code,
        data_path=geo_data_path,
        processed_path=os.path.join(dataset_state.output_dir, f"{accession_code}_processed_data.feather"),
        data_conversion_input=_get_data_conversion_input_or_default(accession_code, state),
        sample_level_qc_input=_get_sample_level_qc_input_or_default(state),
        cpg_level_qc_input=_get_cpg_level_qc_input_or_default(state),
        dnam_qc_input=_get_dnam_qc_input_or_default(state),
        interarray_correlation_qc_input=_get_interarray_correlation_qc_input_or_default(state),
        logger=logger,
    )

    dataset_state.data_conversion_result = qc_results["data_conversion_result"]
    dataset_state.sample_level_qc_result = qc_results["sample_level_qc_result"]
    dataset_state.cpg_level_qc_result = qc_results["cpg_level_qc_result"]
    dataset_state.dnam_qc_result = qc_results["dnam_qc_result"]
    dataset_state.interarray_correlation_qc_result = qc_results["interarray_correlation_qc_result"]
    dataset_state.artifacts = qc_results["artifacts"]
    return_dict["datasets"][accession_code] = dataset_state.model_dump()
    return_dict["datasets"][accession_code]["artifacts"] = consolidate_artifacts(dataset_state.artifacts, qc_results["artifacts"])
    return_dict["config"]["artifacts"] = consolidate_artifacts(state.config.artifacts, qc_results["artifacts"])
    return_dict["datasets"][accession_code]["steps"]["quality_control"]["status"] = "completed"

    deps_init = config["configurable"].get("deps")
    if deps_init is not None and getattr(deps_init, "provenance", None) is not None:
        provenance = deps_init.get_provenance(config["configurable"]["thread_id"])
        if provenance is not None:
            for art in qc_results["artifacts"]:
                provenance.emit_artifact_written(
                    artifact_kind=art.kind,
                    artifact_path=art.path,
                    artifact_sha256=art.sha256,
                    artifact_bytes=art.bytes,
                    accession_code=art.accession_code,
                    step="quality_control",
                )

    progress_message = qc_progress(state)
    return_dict["messages"] = [progress_message]
    return_dict["main_messages"] = [progress_message]

    return Command(update=return_dict)


def quality_control_summarization_node(state: QualityControlSubgraphState) -> QualityControlSubgraphState:
    """
    Summarizes the quality control findings for the datasets in the given state. The function generates a payload containing a summary of the QC results for each dataset, including the accession code, pre-QC sample count, post-QC sample count, and post-QC CpG count. It then creates a ToolMessage with the summary and updates the state with this message to be returned to the user. The function also includes progress messages to indicate the status of the QC summarization process.

    Args:
        state (QualityControlSubgraphState): The current state of the quality control subgraph, which may contain information about the datasets, their quality control results, and any relevant artifacts

    Returns:
        QualityControlSubgraphState: The updated state of the quality control subgraph, which includes messages summarizing the QC findings for the datasets, as well as any progress messages related to the QC summarization process
    """
    payload = {
        "id": "quality-control-summary",
        "rowIdKey": "accession_code",
        "columns": [
            {
                "key": "accession_code",
                "label": "Accession Code",
                "priority": "primary",
                "align": "left",
            },
            {
                "key": "pre_qc_n",
                "label": "(Pre-QC) Sample Count",
                "priority": "primary",
                "align": "right",
                "format": {
                    "kind": "number",
                },
            },
            {
                "key": "post_qc_n",
                "label": "(Post-QC) Sample Count",
                "priority": "primary",
                "align": "right",
                "format": {
                    "kind": "number",
                },
            },
            {
                "key": "post_qc_num_cpgs",
                "label": "(Post-QC) CpG Count",
                "priority": "primary",
                "align": "right",
                "format": {
                    "kind": "number",
                },
            },
        ],
        "rows": [],
    }
    accession_codes = sorted([x for x in state.datasets.keys() if state.datasets[x].steps["quality_control"].status == "completed"])

    for accession_code in accession_codes:
        preqc_methylation_df = load_metadata_aligned_methylation_data(accession_code, state.config.artifacts)
        postqc_methylation_artifact = next(
            (
                artifact
                for artifact in state.config.artifacts
                if artifact.accession_code == accession_code and artifact.kind == "postqc_methylation_data"
            ),
            None,
        )
        postqc_methylation_df = read_feather(postqc_methylation_artifact.path, index_name="subject_id")  # type: ignore

        payload["rows"].append(
            {
                "accession_code": accession_code,
                "pre_qc_n": preqc_methylation_df.shape[0],
                "post_qc_n": postqc_methylation_df.shape[0],
                "post_qc_num_cpgs": postqc_methylation_df.shape[1],
            }
        )

    m = hashlib.sha256()
    for accession_code in sorted(accession_codes):
        m.update(accession_code.encode("utf-8"))
    m.update(b"Quality Control")
    hash = m.hexdigest()

    payload["message"] = (
        f"We performed quality control on {len(accession_codes)} datasets from GEO. Here is a summary of the datasets after the changes:"
    )
    message = ToolMessage(
        id=hash,
        content=payload["message"],
        tool_call_id=hash,
        artifact=payload,
        additional_kwargs={
            "name": "geoDatasetSummary",
            "created_at": datetime.now(UTC).isoformat(),
        },
    )

    progress_message = qc_progress(state)
    return_dict = {"main_messages": [progress_message, message], "messages": [progress_message, message]}
    return Command(update=return_dict)
