__all__ = [
    "start_geo_subgraph",
    "geo_download_node",
    "check_downloads_succeeded",
    "check_platforms_used",
    "check_data_presence",
]

import asyncio
import hashlib
import os
from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from ....contracts.common import ArtifactRef
from ....contracts.geo import (
    GEODownloadBatchInput,
    SupplementaryFileOption,
    SupplementaryFileRanking,
    SupplementaryFileSelectionSubmission,
    build_ranked_supplementary_file_options,
    build_supplementary_file_options,
)
from ....tools.geo import download_geo_datasets, get_platform_metadata, parallel_downloads, rank_supplementary_files
from ....utils.helper import (
    check_step_completion,
    consolidate_artifacts,
    get_accession_codes,
    set_step_status,
    update_progress_tracker,
)
from ....utils.memory import collect as mem_collect
from ....utils.memory import init_tracker
from ....utils.memory import snapshot as mem_snap
from ...graphs.deps import Deps
from ...state.models import GeoDatasetState, GeoIngestionSubgraphState


def _cancel_downstream_steps(return_dict, accession_code):
    """Set all downstream steps to 'canceled' for a failed dataset.

    Args:
        return_dict: Dict with datasets key, mutated in-place.
        accession_code: GEO accession code to cancel steps for.
    """
    ds = return_dict["datasets"][accession_code]
    steps = ds.setdefault("steps", {})
    for step_name in ("extract_metadata_schema", "refine_metadata_schema", "extract_data", "supplementary_file_check"):
        steps[step_name] = set_step_status(
            status="canceled",
            step=steps.get(step_name),
        )


# ----------------------------
# GEO Download Contracts
# ----------------------------


def start_geo_subgraph(state: GeoIngestionSubgraphState, config: RunnableConfig) -> dict[str, Any]:
    init_tracker(os.path.join(os.path.dirname(state.config.output_root), "logs", "memory_tracker.log"))
    mem_snap("subgraph:start")
    return_dict = {}
    return_dict["main_messages"] = [update_progress_tracker(state)]
    return_dict["messages"] = [update_progress_tracker(state)]
    return Command(update=return_dict)


def geo_download_node(state: GeoIngestionSubgraphState, config: RunnableConfig) -> dict[str, Any]:
    """
    Goal is to download GEO datasets based on accession codes in the state. Return dict should update the config and datasets.
    """
    mem_snap("downloads:geo_download_node:entry")
    return_dict = {
        "config": state.config.model_dump(),
        "datasets": {k: v.model_dump() for k, v in state.datasets.items()},
    }
    accession_codes = get_accession_codes(state)
    download_completion = check_step_completion("download_soft", state.datasets, accession_codes)
    valid_check_completion = check_step_completion("check_valid_dataset", state.datasets, accession_codes)
    completed = download_completion and valid_check_completion
    running_accession_codes = [
        x
        for x in accession_codes
        if (
            (not state.datasets.get(x, False))
            and (state.datasets[x].steps["download_soft"].status != "completed")
            and (state.datasets[x].steps["check_valid_dataset"].status != "completed")
        )
        or (state.datasets[x].steps["download_soft"].status == "not_started")
    ]
    if completed or len(running_accession_codes) == 0:
        return Command(update={"main_messages": [update_progress_tracker(state)], "messages": [update_progress_tracker(state)]})

    # Grab the first 5 accession codes to download in this batch (if there are more than 5,
    # the rest will be picked up in the next iteration after we update the state with results and statuses)
    running_accession_codes = sorted(running_accession_codes)[: min(5, len(running_accession_codes))]

    download_inputs = [
        {"accession": accession_code, "output_root": os.path.join(state.config.output_root, accession_code)}
        for accession_code in running_accession_codes
    ]
    batch_download_input = GEODownloadBatchInput.model_validate({"geo_downloads": download_inputs})

    artifacts, supplementary_files, batch_result = download_geo_datasets(state.config, batch_download_input)
    mem_snap("downloads:after_download_geo_datasets")

    deps_init = config["configurable"].get("deps")
    provenance = (
        deps_init.get_provenance(config["configurable"]["thread_id"])
        if deps_init is not None and getattr(deps_init, "provenance", None) is not None
        else None
    )

    for a in artifacts:
        if provenance is not None:
            provenance.emit_artifact_written(
                artifact_kind=a.kind,
                artifact_path=a.path,
                artifact_sha256=a.sha256,
                artifact_bytes=a.bytes,
                accession_code=a.accession_code,
                step="download_soft",
            )

    supplementary_files_dict = {}
    for supp_file in supplementary_files:
        supplementary_files_dict.update(supp_file)

    soft_file_by_accession = {a.accession_code: a for a in artifacts if a.kind == "soft_file"}
    for accession_code in running_accession_codes:
        dataset_result = next((res for res in batch_result.results if res.accession == accession_code), None)
        has_succeeded = dataset_result and dataset_result.status == "success"
        current_status = "completed" if has_succeeded else "failed"
        next_status = "running" if has_succeeded else "canceled"
        other_status = "not_started" if has_succeeded else "canceled"
        platform_metadata = None
        platform_warnings = []
        if has_succeeded:
            soft_artifact = soft_file_by_accession.get(accession_code)
            try:
                platform_metadata = get_platform_metadata(
                    accession_code=accession_code,
                    soft_file_path=soft_artifact.path if soft_artifact is not None else None,
                )
            except Exception as e:
                print(f"Could not determine platform metadata for {accession_code}: {e}")
                platform_metadata = None
                platform_warnings = [f"Could not determine platform metadata for {accession_code}: {e}"]
        if not has_succeeded and provenance is not None:
            provenance.emit_error_raised(
                error_type="DownloadFailed",
                error_message=dataset_result.error if dataset_result else "Unknown download error",
                error_code="GEO_DOWNLOAD_FAILURE",
                accession_code=accession_code,
                step="download_soft",
            )
        return_dict["datasets"][accession_code] = GeoDatasetState(
            status="in_progress",
            steps={  # type: ignore
                "download_soft": set_step_status(status=current_status),
                "check_valid_dataset": set_step_status(status=next_status),
                "extract_metadata_schema": set_step_status(status=other_status),
                "refine_metadata_schema": set_step_status(status=other_status),
                "extract_data": set_step_status(status=other_status),
                "supplementary_file_check": set_step_status(status=other_status),
            },
            accession=accession_code,
            output_dir=os.path.join(state.config.output_root, accession_code),
            platform_metadata=platform_metadata,  # type: ignore
            supplementary_files=supplementary_files_dict.get(accession_code, []),
            download_result=next((res for res in batch_result.results if res.accession == accession_code), None),
            warnings=platform_warnings,
        )

    return_dict["config"]["artifacts"] = consolidate_artifacts([ArtifactRef.model_validate(x) for x in return_dict["config"]["artifacts"]], artifacts)
    return_dict["main_messages"] = [update_progress_tracker(state)]
    return_dict["messages"] = [update_progress_tracker(state)]
    mem_collect("downloads:geo_download_node:exit_collect")
    return Command(update=return_dict)


def _check_downloads_succeeded(return_dict: dict[str, Any]) -> dict[str, Any]:
    accession_code = list(return_dict["datasets"].keys())
    if len(accession_code) != 1:
        raise ValueError(f"Expected exactly one accession code in state for download check, but found {len(accession_code)}: {accession_code}")
    accession_code = accession_code[0]

    dataset_state = return_dict["datasets"][accession_code]
    if dataset_state["steps"]["check_valid_dataset"]["status"] == "failed":
        return return_dict

    download_result = dataset_state["download_result"]
    if download_result["status"] == "failed":
        return_dict["datasets"][accession_code]["status"] = "failed"
        return_dict["datasets"][accession_code]["steps"]["check_valid_dataset"] = set_step_status(
            status="failed", step=return_dict["datasets"][accession_code]["steps"]["check_valid_dataset"]
        )
        return_dict["datasets"][accession_code]["steps"]["extract_metadata_schema"] = set_step_status(
            status="canceled", step=return_dict["datasets"][accession_code]["steps"]["extract_metadata_schema"]
        )
        return_dict["datasets"][accession_code]["steps"]["refine_metadata_schema"] = set_step_status(
            status="canceled", step=return_dict["datasets"][accession_code]["steps"]["refine_metadata_schema"]
        )
        return_dict["datasets"][accession_code]["steps"]["extract_data"] = set_step_status(
            status="canceled", step=return_dict["datasets"][accession_code]["steps"]["extract_data"]
        )
        return_dict["datasets"][accession_code]["steps"]["supplementary_file_check"] = set_step_status(
            status="canceled", step=return_dict["datasets"][accession_code]["steps"]["supplementary_file_check"]
        )
        return_dict["datasets"][accession_code]["errors"].append(
            download_result.error
        )  # TODO: Check to see if dataset doesn't exist vs other kinda error

    return return_dict


def check_downloads_succeeded(state: GeoIngestionSubgraphState, config: RunnableConfig) -> dict[str, Any]:
    mem_snap("downloads:check_downloads_succeeded:entry")
    accession_codes = get_accession_codes(state)
    unstarted_accession_codes = sorted([accession_code for accession_code in accession_codes if not state.datasets.get(accession_code, False)])
    running_accession_codes = sorted(
        [
            accession_code
            for accession_code in accession_codes
            if (accession_code not in unstarted_accession_codes) and (state.datasets[accession_code].steps["check_valid_dataset"].status == "running")
        ]
    )
    current_accession_code = running_accession_codes.pop(0)
    return_dict = {
        "config": state.config.model_dump(),
        "datasets": {current_accession_code: state.datasets[current_accession_code].model_dump()},
    }
    return_dict = _check_downloads_succeeded(return_dict)
    return_dict["messages"] = [update_progress_tracker(state)]
    return_dict["main_messages"] = [update_progress_tracker(state)]
    return Command(update=return_dict)


def _check_is_methylation_dataset(platform_metadata: dict[str, Any] | None = None):
    if not platform_metadata:
        return False
    gpl_whitelist = ["GPL29753", "GPL33022", "GPL21145", "GPL18809", "GPL8490"]
    platform_titles = platform_metadata.get("title", "")
    if any("methylation" in pt.lower() or "methy" in pt.lower() for pt in platform_titles.split(",")):
        return True
    gpls = platform_metadata.get("platform_id", [])
    if any(gpl in gpl_whitelist for gpl in gpls):
        return True
    return False


def _check_platforms_used(return_dict: dict[str, Any]) -> dict[str, Any]:
    # Check that each GEO dataset is a DNA methylation dataset
    for accession_code in return_dict["datasets"].keys():
        platform_metadata = return_dict["datasets"][accession_code].get("platform_metadata", {})
        is_dnam_dataset = _check_is_methylation_dataset(platform_metadata)
        if not is_dnam_dataset or return_dict["datasets"][accession_code]["steps"]["check_valid_dataset"]["status"] == "failed":
            return_dict["datasets"][accession_code]["status"] = "failed"
            return_dict["datasets"][accession_code]["steps"]["check_valid_dataset"] = set_step_status(
                status="failed", step=return_dict["datasets"][accession_code]["steps"]["check_valid_dataset"]
            )
            _cancel_downstream_steps(return_dict, accession_code)
            return_dict["datasets"][accession_code]["is_valid_dataset"] = False
            return_dict["datasets"][accession_code]["errors"].append(
                f"Dataset {accession_code} does not appear to be a DNA methylation dataset. "
                f"As of now, we only support DNA methylation datasets from GEO."
            )

    return return_dict


def check_platforms_used(state: GeoIngestionSubgraphState, config: RunnableConfig) -> dict[str, Any]:
    mem_snap("downloads:check_platforms_used:entry")
    accession_codes = get_accession_codes(state)
    unstarted_accession_codes = sorted([accession_code for accession_code in accession_codes if not state.datasets.get(accession_code, False)])
    running_accession_codes = sorted(
        [
            accession_code
            for accession_code in accession_codes
            if (accession_code not in unstarted_accession_codes) and (state.datasets[accession_code].steps["check_valid_dataset"].status == "running")
        ]
    )
    current_accession_code = running_accession_codes.pop(0)
    return_dict = {
        "config": state.config.model_dump(),
        "datasets": {current_accession_code: state.datasets[current_accession_code].model_dump()},
    }
    return_dict = _check_platforms_used(return_dict)
    return_dict["main_messages"] = [update_progress_tracker(state)]
    return_dict["messages"] = [update_progress_tracker(state)]
    return Command(update=return_dict)


SUPPLEMENTARY_SELECTION_TITLE = "Supplementary File Selection"
SUPPLEMENTARY_SELECTION_DESCRIPTION = (
    "This dataset's GSM samples do not include usable data tables. Select which "
    "supplementary files to download as the methylation data. Processed files often "
    "have Beta or Proc in the file name and are .txt, .csv, or .tsv files. "
    "Alternatively, skip this dataset."
)
SUPPLEMENTARY_SELECTION_INTERRUPT_CONTENT = (
    "This GEO dataset requires you to select the data files. Here are the available "
    "supplementary files below. We suggest selecting the files that look like they "
    "are processed (often will have Beta or Proc in the file name, will be .txt, "
    ".csv, or .tsv files). You can also skip this dataset."
)
SUPPLEMENTARY_SELECTION_DESCRIPTION_RANKED = (
    "This dataset's GSM samples do not include usable data tables. The available "
    "supplementary files have been ranked by how likely they are processed beta or "
    "M-value matrices (file name, size, and a partial content inspection); options "
    "are ordered most-to-least likely and signal intensity files are ranked last. "
    "Select which supplementary files to download as the methylation data. "
    "Alternatively, skip this dataset."
)
SUPPLEMENTARY_SELECTION_INTERRUPT_CONTENT_RANKED = (
    "This GEO dataset requires you to select the data files. The supplementary files "
    "below are ordered by how likely they are processed beta or M-value matrices, "
    "based on file name, size, and a partial content inspection. Files whose "
    "descriptions mention signal intensities or unsupported formats are not "
    "recommended. You can also skip this dataset."
)


def _build_supplementary_selection_review_id(state: GeoIngestionSubgraphState, accession_code: str) -> str:
    """Build a deterministic review card id stable across interrupt and resume.

    Args:
        state: The current state of the GEO ingestion subgraph.
        accession_code: The accession code covered by the review.

    Returns:
        A deterministic SHA-256 hash identifying the review card.
    """
    m = hashlib.sha256()
    m.update(state.run_id.encode("utf-8"))
    m.update(b"supplementary_file_selection")
    m.update(accession_code.encode("utf-8"))
    return m.hexdigest()


def _submission_matches_options(submission: SupplementaryFileSelectionSubmission, options: list[SupplementaryFileOption]) -> bool:
    """Return True when every submitted selection targets an offered option.

    Guards against resuming a pending review with selections from a different card
    (e.g., a stale resubmission).

    Args:
        submission: The parsed human review submission.
        options: The offered supplementary file options.

    Returns:
        True when every submitted selection id matches an offered option id.
    """
    option_ids = {option.id for option in options}
    return all(selection in option_ids for selection in submission.selections)


def _supplementary_file_selection_review(
    state: GeoIngestionSubgraphState,
    config: RunnableConfig,
    *,
    accession_code: str,
    supplementary_files: list[str],
    ranking: SupplementaryFileRanking | None = None,
    description: str = SUPPLEMENTARY_SELECTION_DESCRIPTION,
    interrupt_content: str = SUPPLEMENTARY_SELECTION_INTERRUPT_CONTENT,
) -> SupplementaryFileSelectionSubmission:
    """Pause for human selection of the supplementary data files.

    Builds a typed review card with one option per supplementary file and
    interrupts so the user can select files to download or skip the dataset. On
    resume, the submitted selections are validated against the supplementary file
    selection contract and checked against the offered options before the
    workflow continues. When a *ranking* is provided, options are ordered by
    descending score and carry per-file assessment hints instead of the
    default alphabetical ordering.

    Args:
        state: The current state of the GEO ingestion subgraph.
        config: The configuration for the runnable, carrying the deps.
        accession_code: The GEO accession code the review covers.
        supplementary_files: The supplementary file paths offered for selection.
        ranking: Optional ranked assessment used to order and annotate the
            options (None falls back to the alphabetical option builder).
        description: The description text rendered on the review card.
        interrupt_content: The message content shown alongside the review card.

    Returns:
        The validated human review submission.
    """
    if ranking is not None:
        options = build_ranked_supplementary_file_options(ranking)
    else:
        options = build_supplementary_file_options(supplementary_files)
    review_id = _build_supplementary_selection_review_id(state, accession_code)
    payload = {
        "id": review_id,
        "title": SUPPLEMENTARY_SELECTION_TITLE,
        "description": description,
        "options": [option.model_dump() for option in options],
        "actions": [
            {"id": "skip", "label": "Skip this dataset"},
            {"id": "confirm", "label": "Confirm selection"},
        ],
    }
    tool_message = ToolMessage(
        id=review_id,
        content=interrupt_content,
        tool_call_id=review_id,
        artifact=payload,
        additional_kwargs={
            "name": "geoSupplementaryFileSelection",
            "created_at": datetime.now(UTC).isoformat(),
        },
    )

    deps: Deps | None = config["configurable"].get("deps")  # type: ignore[assignment]
    if deps is not None and deps.provenance is not None:
        prov = deps.get_provenance(config["configurable"].get("thread_id", ""))
        if prov is not None:
            prov.emit_supplementary_selection_requested(
                accession_code=accession_code,
                num_options=len(options),
                step="check_valid_dataset",
            )

    selection = interrupt(tool_message.model_dump())
    attempts = 0
    while True:
        try:
            submission_data = selection.get("data", {}) if isinstance(selection, dict) else {}
            submission = SupplementaryFileSelectionSubmission.model_validate(submission_data)
            if not _submission_matches_options(submission, options):
                raise ValueError("submitted selections do not match any offered supplementary files")
            break
        except (ValidationError, ValueError):
            attempts += 1
            if attempts >= 3:
                raise
            selection = interrupt(tool_message.model_dump())

    if deps is not None and deps.provenance is not None:
        prov = deps.get_provenance(config["configurable"].get("thread_id", ""))
        if prov is not None:
            prov.emit_supplementary_selection_applied(
                accession_code=accession_code,
                action=submission.action,
                selections=submission.selections,
                step="check_valid_dataset",
            )
    return submission


async def _rank_or_fallback(
    state: GeoIngestionSubgraphState,
    config: RunnableConfig,
    accession_code: str,
    return_dict: dict[str, Any],
) -> SupplementaryFileRanking | None:
    """Rank supplementary files when enabled, degrading to None on failure.

    The ranking runs on a worker thread so the short HTTP fetches do not
    block the event loop. Any failure falls back to the unranked
    selection card and records a warning on the dataset state.

    Args:
        state: The current state of the GEO ingestion subgraph.
        config: The runnable config carrying the deps.
        accession_code: The GEO accession code being ranked.
        return_dict: The node update dict; dataset warnings are appended
            in-place.

    Returns:
        The ranking on success, or None when ranking is disabled or failed.
    """
    if not getattr(state.config, "rank_supplementary_files", False):
        return None
    supplementary_files = return_dict["datasets"][accession_code].get("supplementary_files", [])
    try:
        ranking = await asyncio.to_thread(
            rank_supplementary_files,
            accession_code,
            supplementary_files,
            getattr(state.config, "supplementary_sniff_bytes", 65536),
        )
    except Exception as e:
        return_dict["datasets"][accession_code]["warnings"].append(
            f"Supplementary file ranking failed for {accession_code}: {e}. Falling back to unranked selection."
        )
        return None
    for warning in ranking.warnings:
        return_dict["datasets"][accession_code]["warnings"].append(f"Supplementary file ranking: {warning}")
    deps_init = config["configurable"].get("deps")
    if deps_init is not None and getattr(deps_init, "provenance", None) is not None:
        provenance = deps_init.get_provenance(config["configurable"]["thread_id"])
        if provenance is not None:
            provenance.emit_supplementary_ranking_completed(
                accession_code=accession_code,
                rankings=[rank.model_dump() for rank in ranking.ranks],
                warnings=ranking.warnings,
                step="check_valid_dataset",
            )
    return ranking


async def _check_if_data_present(
    artifacts: list[Any], return_dict: dict[str, Any], state: GeoIngestionSubgraphState, config: RunnableConfig
) -> dict[str, Any]:
    accession_code = list(return_dict["datasets"].keys())[0]
    methylation_data_path = next((a for a in artifacts if a.accession_code == accession_code and a.kind == "preqc_methylation_data"), None)
    feather_size = os.path.getsize(methylation_data_path.path)  # type: ignore
    if feather_size < 2048:
        supplementary_files = return_dict["datasets"][accession_code].get("supplementary_files", [])
        if supplementary_files:
            ranking = await _rank_or_fallback(state, config, accession_code, return_dict)
            if ranking is not None:
                description = SUPPLEMENTARY_SELECTION_DESCRIPTION_RANKED
                interrupt_content = SUPPLEMENTARY_SELECTION_INTERRUPT_CONTENT_RANKED
            else:
                description = SUPPLEMENTARY_SELECTION_DESCRIPTION
                interrupt_content = SUPPLEMENTARY_SELECTION_INTERRUPT_CONTENT
            submission = _supplementary_file_selection_review(
                state,
                config,
                accession_code=accession_code,
                supplementary_files=supplementary_files,
                ranking=ranking,
                description=description,
                interrupt_content=interrupt_content,
            )

            if submission.action == "skip":
                return_dict["datasets"][accession_code]["status"] = "completed"
                return_dict["datasets"][accession_code]["steps"]["check_valid_dataset"] = set_step_status(
                    status="completed", step=return_dict["datasets"][accession_code]["steps"]["check_valid_dataset"]
                )
                _cancel_downstream_steps(return_dict, accession_code)
                return_dict["datasets"][accession_code]["errors"].append(
                    f"Dataset {accession_code} does not appear to have any GSM samples with data tables, "
                    "and user chose to skip after being prompted with available supplementary files."
                )
            else:
                file_by_basename = {os.path.basename(file): file for file in supplementary_files}
                selections = [file_by_basename[selection_id] for selection_id in submission.selections]
                return_dict["_supplementary_selections"] = selections
                return_dict["_supplementary_destdir"] = return_dict["datasets"][accession_code]["output_dir"]
                return_dict["_interrupted"] = True
        else:
            return_dict["datasets"][accession_code]["status"] = "completed"
            return_dict["datasets"][accession_code]["steps"]["check_valid_dataset"] = set_step_status(
                status="failed", step=return_dict["datasets"][accession_code]["steps"]["check_valid_dataset"]
            )
            _cancel_downstream_steps(return_dict, accession_code)
            return_dict["datasets"][accession_code]["errors"].append(
                f"Dataset {accession_code} does not appear to have any GSM samples with data tables."
            )
    else:
        return_dict["datasets"][accession_code]["steps"]["check_valid_dataset"] = set_step_status(
            status="completed", step=return_dict["datasets"][accession_code]["steps"]["check_valid_dataset"]
        )
        return_dict["datasets"][accession_code]["steps"]["extract_metadata_schema"] = set_step_status(
            status="running", step=return_dict["datasets"][accession_code]["steps"]["extract_metadata_schema"]
        )
        return_dict["datasets"][accession_code]["steps"]["refine_metadata_schema"] = set_step_status(
            status="not_started", step=return_dict["datasets"][accession_code]["steps"]["refine_metadata_schema"]
        )
        return_dict["datasets"][accession_code]["steps"]["extract_data"] = set_step_status(
            status="not_started", step=return_dict["datasets"][accession_code]["steps"]["extract_data"]
        )
        return_dict["datasets"][accession_code]["steps"]["supplementary_file_check"] = set_step_status(
            status="not_started", step=return_dict["datasets"][accession_code]["steps"]["supplementary_file_check"]
        )
        return_dict["datasets"][accession_code]["is_valid_dataset"] = True
    return return_dict


async def check_data_presence(state: GeoIngestionSubgraphState, config: RunnableConfig) -> dict[str, Any]:
    mem_snap("downloads:check_data_presence:entry")
    accession_codes = get_accession_codes(state)
    download_completion = check_step_completion("download_soft", state.datasets, accession_codes)
    valid_check_completion = check_step_completion("check_valid_dataset", state.datasets, accession_codes)
    completed = download_completion and valid_check_completion
    if completed:
        return Command(update={}, goto="download_soft_file")
    unstarted_accession_codes = sorted([accession_code for accession_code in accession_codes if not state.datasets.get(accession_code, False)])
    running_accession_codes = sorted(
        [
            accession_code
            for accession_code in accession_codes
            if (accession_code not in unstarted_accession_codes) and (state.datasets[accession_code].steps["check_valid_dataset"].status == "running")
        ]
    )
    current_accession_code = running_accession_codes.pop(0)
    artifacts = [a for a in state.config.artifacts if a.kind == "preqc_methylation_data" and a.accession_code == current_accession_code]
    return_dict = {
        "config": state.config.model_dump(),
        "datasets": {current_accession_code: state.datasets[current_accession_code].model_dump()},
    }
    return_dict = await _check_if_data_present(artifacts, return_dict, state, config)

    selections = return_dict.pop("_supplementary_selections", None)
    destdir = return_dict.pop("_supplementary_destdir", None)
    interrupted = return_dict.pop("_interrupted", False)

    if interrupted and selections is not None and destdir is not None:
        download_results = await asyncio.to_thread(parallel_downloads, current_accession_code, selections, destdir)
        return_dict["config"]["artifacts"] = consolidate_artifacts(
            [ArtifactRef.model_validate(x) for x in return_dict["config"]["artifacts"]],
            download_results["artifacts"],
        )
        return_dict["datasets"][current_accession_code]["supplementary_data"] = (
            {artifact.sha256: "pending" for artifact in download_results["artifacts"]}
            if return_dict["datasets"][current_accession_code].get("supplementary_data", None) is None
            else return_dict["datasets"][current_accession_code]["supplementary_data"]
        )
        return_dict["datasets"][current_accession_code]["steps"]["check_valid_dataset"] = set_step_status(
            status="completed", step=return_dict["datasets"][current_accession_code]["steps"]["check_valid_dataset"]
        )
        return_dict["datasets"][current_accession_code]["steps"]["extract_metadata_schema"] = set_step_status(
            status="running", step=return_dict["datasets"][current_accession_code]["steps"]["extract_metadata_schema"]
        )
        return_dict["datasets"][current_accession_code]["steps"]["refine_metadata_schema"] = set_step_status(
            status="not_started",
            step=return_dict["datasets"][current_accession_code]["steps"]["refine_metadata_schema"],
        )
        return_dict["datasets"][current_accession_code]["steps"]["extract_data"] = set_step_status(
            status="not_started", step=return_dict["datasets"][current_accession_code]["steps"]["extract_data"]
        )
        return_dict["datasets"][current_accession_code]["steps"]["supplementary_file_check"] = set_step_status(
            status="not_started",
            step=return_dict["datasets"][current_accession_code]["steps"]["supplementary_file_check"],
        )
        return_dict["datasets"][current_accession_code]["is_valid_dataset"] = True

    state.datasets[current_accession_code] = GeoDatasetState(**return_dict["datasets"][current_accession_code])
    return_dict["main_messages"] = [update_progress_tracker(state)]
    return_dict["messages"] = [update_progress_tracker(state)]
    return Command(update=return_dict)
