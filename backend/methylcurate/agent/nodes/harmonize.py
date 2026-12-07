__all__ = [
    "cell_type_harmonization_node",
    "cell_type_harmonization_review_node",
    "disease_group_mapping_node",
    "disease_group_harmonization_review_node",
    "disease_harmonization_node",
    "disease_harmonization_review_node",
    "harmonization_summary_node",
    "higher_level_disease_mapping_node",
    "higher_level_tissue_mapping_node",
    "sex_harmonization_node",
    "sex_harmonization_review_node",
    "tissue_group_mapping_node",
    "tissue_group_harmonization_review_node",
    "tissue_harmonization_node",
    "tissue_harmonization_review_node",
]

import hashlib
import json
import os
from datetime import UTC, datetime
from typing import TypedDict

import pandas as pd
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from ...contracts.common import ArtifactRef
from ...contracts.harmonize import (
    ApprovedLabelMappingSet,
    HarmonizationDecisionCacheEntry,
    HarmonizationReviewItem,
    HarmonizationReviewSubmission,
    LabelMappingSet,
)
from ...tools.harmonize import (
    _harmonize_ontology_group_labels,
    _harmonize_ontology_labels,
    _harmonize_sex_labels,
    apply_harmonization_review_decisions,
    build_harmonization_review_items,
    compute_labels_sha256,
    load_harmonization_decision_cache,
    save_harmonization_decision_cache,
)
from ...utils.helper import (
    check_step_completion,
    compute_sha256,
    consolidate_artifacts,
    get_accession_codes,
    harmonization_summary_message,
    update_harmonization_progress_tracker,
)
from ..graphs.deps import Deps
from ..state.models import HarmonizationSubgraphState


def _find_artifact_by_kind(accession_code, kind, artifacts):
    """Retrieve the first ArtifactRef matching accession_code and kind.

    Args:
        accession_code: GEO accession code to match.
        kind: Artifact kind string to match.
        artifacts: List of ArtifactRef objects to search.

    Returns:
        The matching ArtifactRef, or None if not found.
    """
    for artifact in artifacts:
        if artifact.accession_code == accession_code and artifact.kind == kind:
            return artifact
    return None


def _save_artifact_pair(return_dict, accession_code, guessed, harmonized, kind_prefix, output_dir, config=None, candidates=None):
    """Write guessed and harmonized label sets as JSON and register ArtifactRefs.

    Args:
        return_dict: State update dict (mutated in-place with artifacts).
        accession_code: GEO accession code.
        guessed: LabelMappingSet with human-readable guesses.
        harmonized: LabelMappingSet with ontology selections.
        kind_prefix: Prefix for artifact kind strings (e.g. "disease").
        output_dir: Directory to write JSON files into.
        config: Optional RunnableConfig for provenance logging.
        candidates: Optional dict of interpreted concept -> OLS candidate entries to persist
            for the human review override options.

    Returns:
        List of new ArtifactRef objects appended to return_dict["config"]["artifacts"].
    """
    harmonization_dir = os.path.join(output_dir, "harmonization")
    os.makedirs(harmonization_dir, exist_ok=True)
    guessed_path = os.path.join(harmonization_dir, f"guessed_{kind_prefix}_labels.json")
    harmonized_path = os.path.join(harmonization_dir, f"harmonized_{kind_prefix}_labels.json")
    with open(guessed_path, "w") as f:
        json.dump(guessed.model_dump(), f, indent=2)
    with open(harmonized_path, "w") as f:
        json.dump(harmonized.model_dump(), f, indent=2)
    guessed_sha = compute_sha256(guessed_path, is_path=True)
    harmonized_sha = compute_sha256(harmonized_path, is_path=True)
    artifacts = [
        ArtifactRef.model_validate(
            {
                "accession_code": accession_code,
                "path": guessed_path,
                "kind": f"{kind_prefix}_label_guessing",
                "sha256": guessed_sha,
                "bytes": os.path.getsize(guessed_path),
                "created_at": datetime.now(UTC).isoformat(),
            }
        ),
        ArtifactRef.model_validate(
            {
                "accession_code": accession_code,
                "path": harmonized_path,
                "kind": f"{kind_prefix}_label_harmonization",
                "sha256": harmonized_sha,
                "bytes": os.path.getsize(harmonized_path),
                "created_at": datetime.now(UTC).isoformat(),
            }
        ),
    ]
    if candidates is not None:
        candidates_path = os.path.join(harmonization_dir, f"{kind_prefix}_label_candidates.json")
        with open(candidates_path, "w") as f:
            json.dump({"candidates": candidates}, f, indent=2)
        artifacts.append(
            ArtifactRef.model_validate(
                {
                    "accession_code": accession_code,
                    "path": candidates_path,
                    "kind": f"{kind_prefix}_label_candidates",
                    "sha256": compute_sha256(candidates_path, is_path=True),
                    "bytes": os.path.getsize(candidates_path),
                    "created_at": datetime.now(UTC).isoformat(),
                }
            )
        )
    return_dict["config"]["artifacts"] = consolidate_artifacts(
        [ArtifactRef.model_validate(a) for a in return_dict["config"]["artifacts"]],
        artifacts,
    )
    if config is not None:
        deps: Deps = config["configurable"].get("deps")  # type: ignore[assignment]
        if deps is not None and deps.provenance is not None:
            prov = deps.get_provenance(config["configurable"]["thread_id"])
            if prov is not None:
                step = return_dict.get("_current_step")
                for a in artifacts:
                    prov.emit_artifact_written(
                        artifact_kind=a.kind,
                        artifact_path=a.path,
                        artifact_sha256=a.sha256,
                        artifact_bytes=a.bytes,
                        accession_code=accession_code,
                        step=step,
                    )
    return artifacts


def _save_approved_artifact(return_dict, accession_code, approved: ApprovedLabelMappingSet, kind_prefix, output_dir, config=None):
    """Write the human-approved label set as JSON and register an ArtifactRef.

    Args:
        return_dict: State update dict (mutated in-place with artifacts).
        accession_code: GEO accession code.
        approved: ApprovedLabelMappingSet with the reviewed mappings.
        kind_prefix: Prefix for artifact kind strings (e.g. "disease").
        output_dir: Directory to write the JSON file into.
        config: Optional RunnableConfig for provenance logging.

    Returns:
        The new ArtifactRef appended to return_dict["config"]["artifacts"].
    """
    harmonization_dir = os.path.join(output_dir, "harmonization")
    os.makedirs(harmonization_dir, exist_ok=True)
    approved_path = os.path.join(harmonization_dir, f"approved_{kind_prefix}_labels.json")
    with open(approved_path, "w") as f:
        json.dump(approved.model_dump(), f, indent=2)
    approved_sha = compute_sha256(approved_path, is_path=True)
    artifact = ArtifactRef.model_validate(
        {
            "accession_code": accession_code,
            "path": approved_path,
            "kind": f"{kind_prefix}_label_harmonization_approved",
            "sha256": approved_sha,
            "bytes": os.path.getsize(approved_path),
            "created_at": datetime.now(UTC).isoformat(),
        }
    )
    return_dict["config"]["artifacts"] = consolidate_artifacts(
        [ArtifactRef.model_validate(a) for a in return_dict["config"]["artifacts"]],
        [artifact],
    )
    if config is not None:
        deps: Deps = config["configurable"].get("deps")  # type: ignore[assignment]
        if deps is not None and deps.provenance is not None:
            prov = deps.get_provenance(config["configurable"]["thread_id"])
            if prov is not None:
                prov.emit_artifact_written(
                    artifact_kind=artifact.kind,
                    artifact_path=artifact.path,
                    artifact_sha256=artifact.sha256,
                    artifact_bytes=artifact.bytes,
                    accession_code=accession_code,
                    step=return_dict.get("_current_step"),
                )
    return artifact


def _get_metadata_cache(accession_code: str, artifacts: list[ArtifactRef]):
    """Return the metadata cache dict for an accession code, or None."""
    artifact = _find_artifact_by_kind(accession_code, "metadata_cache", artifacts)
    if artifact is not None:
        with open(artifact.path) as f:
            return json.load(f)
    return None


def _get_sample_metadata(accession_code: str, artifacts: list[ArtifactRef]) -> pd.DataFrame | None:
    """Return sample metadata DataFrame for an accession code, or None."""
    artifact = _find_artifact_by_kind(accession_code, "dataset_metadata", artifacts)
    if artifact is not None:
        return pd.read_csv(artifact.path, index_col=0)
    return None


def _get_extraction_protocol(accession_code: str, artifacts: list[ArtifactRef]):
    """Return the extraction protocol dict for an accession code, or None."""
    artifact = _find_artifact_by_kind(accession_code, "metadata_extraction_protocol", artifacts)
    if artifact is not None:
        with open(artifact.path) as f:
            return json.load(f)
    return None


def _get_guess_results(target_type: str, accession_code: str | None, artifacts: list[ArtifactRef]) -> LabelMappingSet:
    """Return the label guessing LabelMappingSet, or raise ValueError if absent."""
    artifact = _find_artifact_by_kind(accession_code, f"{target_type}_label_guessing", artifacts)
    if artifact is not None:
        return LabelMappingSet.model_validate(json.load(open(artifact.path)))
    raise ValueError(f"No harmonization results found for {target_type} and accession code {accession_code}")


def _get_harmonization_results(target_type: str, accession_code: str | None, artifacts: list[ArtifactRef]) -> LabelMappingSet:
    """Return the label harmonization LabelMappingSet, or raise ValueError if absent."""
    artifact = _find_artifact_by_kind(accession_code, f"{target_type}_label_harmonization", artifacts)
    if artifact is not None:
        return LabelMappingSet.model_validate(json.load(open(artifact.path)))
    raise ValueError(f"No harmonization results found for {target_type} and accession code {accession_code}")


def _get_candidates_results(target_type: str, accession_code: str | None, artifacts: list[ArtifactRef]) -> dict:
    """Return the OLS candidates dict for a concept and accession code, or an empty dict."""
    artifact = _find_artifact_by_kind(accession_code, f"{target_type}_label_candidates", artifacts)
    if artifact is not None:
        with open(artifact.path) as f:
            payload = json.load(f)
        return payload.get("candidates", {}) if isinstance(payload, dict) else {}
    return {}


def _get_approved_results(target_type: str, accession_code: str | None, artifacts: list[ArtifactRef]) -> ApprovedLabelMappingSet | None:
    """Return the human-approved label mapping set, or None if absent."""
    artifact = _find_artifact_by_kind(accession_code, f"{target_type}_label_harmonization_approved", artifacts)
    if artifact is not None:
        return ApprovedLabelMappingSet.model_validate(json.load(open(artifact.path)))
    return None


def _decision_cache_source_labels(concept: str, sample_metadata: pd.DataFrame | None, extraction_protocol: dict | None) -> list[str]:
    """Compute the raw source labels used for the decision cache key.

    Mirrors the label set that ends up in the review items: for disease, the
    control label is filtered out of the column and re-added as its own
    mapping, and empty labels are dropped when no control is configured
    (matching _harmonize_ontology_labels). Returns an empty list when the
    sample metadata is unavailable.

    Args:
        concept: The concept being harmonized (e.g. "disease").
        sample_metadata: The sample metadata DataFrame, or None.
        extraction_protocol: The extraction protocol dict for a dataset, or None.

    Returns:
        The sorted raw source labels that identify the data for the cache key.
    """
    if sample_metadata is None:
        return []
    column_name = _REVIEW_CONCEPT_CONFIGS[concept]["column_name"]
    labels = sorted({str(x) for x in sample_metadata[column_name].unique()})
    if concept == "disease":
        control_label = ""
        if extraction_protocol is not None:
            protocol_entry = extraction_protocol.get("disease_status", {})
            control_label = (protocol_entry.get("extraction", {}) or {}).get("control_value") or ""
        if control_label:
            labels = sorted({label for label in labels if label.lower() != control_label.lower()} | {control_label})
        else:
            labels = [label for label in labels if label != ""]
    return labels


def _try_load_decision_cache_entry(
    state: HarmonizationSubgraphState,
    config: RunnableConfig,
    *,
    concept: str,
    accession_code: str,
    field_name: str,
    source_labels: list[str],
) -> HarmonizationDecisionCacheEntry | None:
    """Return a cached decision entry when reuse is enabled and an exact match exists.

    Args:
        state: The current state of the harmonization subgraph.
        config: The configuration for the runnable, carrying the LLM deps.
        concept: The concept being harmonized (e.g. "disease").
        accession_code: The GEO accession code.
        field_name: The native metadata field name.
        source_labels: The raw source labels that identify the data being harmonized.

    Returns:
        The matching cache entry, or None when reuse is disabled or no match exists.
    """
    deps = config["configurable"].get("deps")
    if deps is None:
        return None
    llm_cfg = getattr(deps.llm, "config", None)
    if llm_cfg is None:
        return None
    if not getattr(llm_cfg, "reuse_harmonization_decisions", True):
        return None
    return load_harmonization_decision_cache(
        getattr(deps, "cache_root", None),
        model=llm_cfg.model,
        provider=llm_cfg.provider,
        accession_code=accession_code,
        concept=concept,
        field_name=field_name,
        source_labels=source_labels,
    )


def _cached_candidates_as_dict(entry: HarmonizationDecisionCacheEntry) -> dict:
    """Convert a cache entry's candidates into the raw dict form used by artifact saving."""
    return {key: [candidate.model_dump() for candidate in entries] for key, entries in entry.candidates.items()}


def _save_decision_cache_entry(
    state: HarmonizationSubgraphState,
    config: RunnableConfig,
    *,
    concept: str,
    accession_code: str,
    review_context: dict,
    approved: ApprovedLabelMappingSet,
    decisions: list,
) -> None:
    """Persist the reviewed harmonization snapshot to the model-scoped decision cache.

    The entry records the model that produced the proposals, the identity of the data,
    and the full reviewed pipeline, so a later run with the same data and model can
    replay the mapping and pre-fill the review.

    Args:
        state: The current state of the harmonization subgraph.
        config: The configuration for the runnable, carrying the LLM deps.
        concept: The concept being reviewed (e.g. "disease").
        accession_code: The GEO accession code.
        review_context: The per-accession review context (selection, guessed, candidates, labels).
        approved: The approved mapping set produced by the review.
        decisions: The human decisions submitted for this accession.
    """
    deps = config["configurable"].get("deps")
    if deps is None:
        return
    llm_cfg = getattr(deps.llm, "config", None)
    if llm_cfg is None:
        return
    labels = review_context.get("labels")
    if labels is None:
        return
    field_name = review_context["field_name"]
    entry = HarmonizationDecisionCacheEntry(
        model=llm_cfg.model,
        provider=llm_cfg.provider,
        accession_code=accession_code,
        concept=concept,
        field_name=field_name,
        labels_sha256=compute_labels_sha256(accession_code, concept, field_name, labels),
        created_at=datetime.now(UTC).isoformat(),
        origin_run_id=state.run_id,
        guessed=review_context["guessed"],
        selection=review_context["selection"],
        candidates=review_context["candidates"],
        approved=approved,
        decisions=decisions,
    )
    save_harmonization_decision_cache(getattr(deps, "cache_root", None), entry)
    _emit_decision_cache_written(config, concept=concept, accession_code=accession_code, entry=entry)


def _emit_decision_cache_hit(config: RunnableConfig, *, concept: str, accession_code: str, entry: HarmonizationDecisionCacheEntry) -> None:
    """Emit a provenance event for a decision cache hit, when provenance is available."""
    deps = config["configurable"].get("deps")
    if deps is None:
        return
    llm_cfg = getattr(deps.llm, "config", None)
    if llm_cfg is None:
        return
    prov = deps.get_provenance(config["configurable"].get("thread_id", ""))
    if prov is not None:
        prov.emit_harmonization_decision_cache_hit(
            concept=concept,
            accession_code=accession_code,
            model=llm_cfg.model,
            provider=llm_cfg.provider,
            labels_sha256=entry.labels_sha256,
        )


def _emit_decision_cache_written(config: RunnableConfig, *, concept: str, accession_code: str, entry: HarmonizationDecisionCacheEntry) -> None:
    """Emit a provenance event for a decision cache write, when provenance is available."""
    deps = config["configurable"].get("deps")
    if deps is None:
        return
    llm_cfg = getattr(deps.llm, "config", None)
    if llm_cfg is None:
        return
    prov = deps.get_provenance(config["configurable"].get("thread_id", ""))
    if prov is not None:
        prov.emit_harmonization_decision_cache_written(
            concept=concept,
            accession_code=accession_code,
            model=llm_cfg.model,
            provider=llm_cfg.provider,
            labels_sha256=entry.labels_sha256,
        )


async def disease_harmonization_node(state: HarmonizationSubgraphState, config: RunnableConfig):
    """
    Performs disease harmonization for a given state and configuration.
    The function first checks if the disease harmonization step has already been completed for all datasets in the state. If it has, it returns a Command with an update that includes messages to update the harmonization progress tracker. If not, it identifies the accession codes for which the disease harmonization step is still running or not started, and selects one accession code to process.
    For the selected accession code, the function retrieves the metadata cache, sample metadata, and extraction protocol from the artifacts. If any of these are missing, or if the extraction protocol indicates that disease status is missing or should not be extracted, the function updates the state to mark the disease harmonization steps as canceled for that accession code and returns a Command with the updated state.
    If the necessary information is available, the function calls the _harmonize_ontology_labels helper function to perform disease label harmonization. The guessed and harmonized disease labels are then saved as JSON artifacts, and the state is updated to mark the disease harmonization step as completed and the disease grouping step as running for that accession code. Finally, a Command with the updated state is returned.

    Args:
        state (HarmonizationSubgraphState): The current state of the harmonization subgraph
        config (RunnableConfig): The configuration for the runnable, which may include parameters for the harmonization process.

    Returns:
        Command: A Command object containing the updates to the state after performing disease harmonization.
    """
    accession_codes = get_accession_codes(state)
    if check_step_completion("map_disease_labels_to_ontology", state.datasets, accession_codes):
        return Command(
            update={
                "main_messages": [update_harmonization_progress_tracker(state)],
                "messages": [update_harmonization_progress_tracker(state)],
            }
        )
    running_accession_codes = sorted(
        [
            accession_code
            for accession_code in accession_codes
            if state.datasets[accession_code].steps["map_disease_labels_to_ontology"].status in {"running", "not_started"}
        ]
    )
    accession_code = running_accession_codes.pop(0)
    harmonization_dir = os.path.join(state.datasets[accession_code].output_dir, "harmonization")
    os.makedirs(harmonization_dir, exist_ok=True)
    return_dict = {
        "config": state.config.model_dump(),
        "datasets": {accession_code: state.datasets[accession_code].model_dump()},
    }
    metadata_cache = _get_metadata_cache(accession_code, state.config.artifacts)
    sample_metadata = _get_sample_metadata(accession_code, state.config.artifacts)
    extraction_protocol = _get_extraction_protocol(accession_code, state.config.artifacts)
    if any(x is None for x in [metadata_cache, sample_metadata, extraction_protocol]):
        return_dict["datasets"][accession_code]["steps"]["map_disease_labels_to_ontology"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["review_disease_labels"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["map_disease_group_labels"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["review_disease_group_labels"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["group_disease_labels"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["map_tissue_labels_to_ontology"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["review_tissue_labels"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["map_tissue_group_labels"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["review_tissue_group_labels"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["group_tissue_labels"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["map_cell_type_labels_to_ontology"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["review_cell_type_labels"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["harmonize_sex_labels"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["review_sex_labels"]["status"] = "canceled"
        completed_state = state.model_copy(deep=True)
        completed_state.datasets[accession_code].steps["harmonize_sex_labels"].status = "completed"
        return_dict["messages"] = [update_harmonization_progress_tracker(completed_state)]
        return_dict["main_messages"] = [update_harmonization_progress_tracker(completed_state)]
        return Command(update=return_dict)
    if extraction_protocol["disease_status"]["status"] == "missing":
        return_dict["datasets"][accession_code]["steps"]["map_disease_labels_to_ontology"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["review_disease_labels"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["group_disease_labels"]["status"] = "canceled"
        return Command(update=return_dict)
    elif extraction_protocol["disease_status"]["extraction"]["field_name"] == "default":
        return_dict["datasets"][accession_code]["steps"]["map_disease_labels_to_ontology"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["review_disease_labels"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["group_disease_labels"]["status"] = "canceled"
        return Command(update=return_dict)

    cached_entry = _try_load_decision_cache_entry(
        state,
        config,
        concept="disease",
        accession_code=accession_code,
        field_name=extraction_protocol["disease_status"]["extraction"]["field_name"],
        source_labels=_decision_cache_source_labels("disease", sample_metadata, extraction_protocol),
    )
    if cached_entry is not None and cached_entry.guessed is not None:
        _emit_decision_cache_hit(config, concept="disease", accession_code=accession_code, entry=cached_entry)
        guessed_disease_labels = cached_entry.guessed
        harmonized_disease_labels = cached_entry.selection
        disease_candidates = _cached_candidates_as_dict(cached_entry)
    else:
        guessed_disease_labels, disease_candidates, harmonized_disease_labels = await _harmonize_ontology_labels(
            metadata_cache,
            extraction_protocol,
            sample_metadata,  # type: ignore
            config,
            ontology="mondo",
            column_name="Disease_Status",
        )
    return_dict["_current_step"] = "map_disease_labels_to_ontology"
    _save_artifact_pair(
        return_dict,
        accession_code,
        guessed_disease_labels,
        harmonized_disease_labels,
        "disease",
        state.datasets[accession_code].output_dir,
        config=config,
        candidates=disease_candidates,
    )
    return_dict["datasets"][accession_code]["steps"]["map_disease_labels_to_ontology"]["status"] = "completed"
    return_dict["datasets"][accession_code]["steps"]["review_disease_labels"]["status"] = "running"
    return_dict["messages"] = [update_harmonization_progress_tracker(state)]
    return_dict["main_messages"] = [update_harmonization_progress_tracker(state)]
    return Command(update=return_dict)


async def disease_group_mapping_node(state: HarmonizationSubgraphState, config: RunnableConfig):
    """
    Performs higher level disease group label mapping for the datasets in the given state and configuration. The function first checks if the disease group mapping step has already been completed for all datasets in the state. If it has, it returns a Command with an update that includes messages to update the harmonization progress tracker. If not, it identifies the accession codes for which the disease group mapping step is still running or not started, and retrieves the human-approved disease mappings for those accession codes. It then extracts the harmonized disease labels from the approved mappings and calls the _harmonize_ontology_group_labels helper function to perform higher level disease label mapping. The resulting group guess, selection, and candidates are persisted as concept-level artifacts so the subsequent human review can gate them before the finalized CSV is written. The state is updated to mark the disease group mapping step as completed and the disease group review step as running for the processed accession codes, and a Command with the updated state is returned.

    Args:
        state (HarmonizationSubgraphState): The current state of the harmonization subgraph
        config (RunnableConfig): The configuration for the runnable, which may include parameters for the harmonization process.

    Returns:
        Command: A Command object containing the updates to the state after performing higher level disease group label mapping
    """
    accession_codes = get_accession_codes(state)
    if check_step_completion("map_disease_group_labels", state.datasets, accession_codes):
        return Command(
            update={
                "main_messages": [update_harmonization_progress_tracker(state)],
                "messages": [update_harmonization_progress_tracker(state)],
            }
        )
    running_accession_codes = sorted(
        [
            accession_code
            for accession_code in accession_codes
            if state.datasets[accession_code].steps["map_disease_group_labels"].status in {"running", "not_started"}
        ]
    )
    return_dict = {
        "config": state.config.model_dump(),
        "datasets": {accession_code: state.datasets[accession_code].model_dump() for accession_code in running_accession_codes},
    }
    approved_by_accession = {}
    for accession_code in running_accession_codes:
        approved = _get_approved_results("disease", accession_code, state.config.artifacts)
        if approved is None or not approved.mappings:
            return_dict["datasets"][accession_code]["steps"]["map_disease_group_labels"]["status"] = "canceled"
            return_dict["datasets"][accession_code]["steps"]["review_disease_group_labels"]["status"] = "canceled"
            return_dict["datasets"][accession_code]["steps"]["group_disease_labels"]["status"] = "canceled"
            continue
        approved_by_accession[accession_code] = approved
    if not approved_by_accession:
        return_dict["messages"] = [update_harmonization_progress_tracker(state)]
        return_dict["main_messages"] = [update_harmonization_progress_tracker(state)]
        return Command(update=return_dict)

    harmonized_labels = sorted({m.standardized_term for approved in approved_by_accession.values() for m in approved.mappings})

    (
        granular_to_coarse_disease_label_mapping,
        disease_group_candidates,
        disease_group_harmonization_mapping,
    ) = await _harmonize_ontology_group_labels(harmonized_labels, config, ontology="mondo")

    return_dict["_current_step"] = "map_disease_group_labels"
    _save_artifact_pair(
        return_dict,
        None,
        granular_to_coarse_disease_label_mapping,
        disease_group_harmonization_mapping,
        "disease_group",
        state.config.output_root,
        config=config,
        candidates=disease_group_candidates,
    )
    for accession_code in approved_by_accession:
        return_dict["datasets"][accession_code]["steps"]["map_disease_group_labels"]["status"] = "completed"
        return_dict["datasets"][accession_code]["steps"]["review_disease_group_labels"]["status"] = "running"
    return_dict["messages"] = [update_harmonization_progress_tracker(state)]
    return_dict["main_messages"] = [update_harmonization_progress_tracker(state)]
    return Command(update=return_dict)


async def higher_level_disease_mapping_node(state: HarmonizationSubgraphState, config: RunnableConfig):
    """
    Finalizes the disease harmonization metadata table for the datasets in the given state and configuration. The function first checks if the disease grouping step has already been completed for all datasets in the state. If it has, it returns a Command with an update that includes messages to update the harmonization progress tracker. If not, it identifies the accession codes for which the disease grouping step is still running or not started, and retrieves the human-approved disease mappings for those accession codes along with the human-approved concept-level disease group mapping. The approved mappings are joined per dataset into a mapping from raw disease labels to harmonized group labels, including the granular and group review provenance columns, which is saved as a CSV artifact. The state is updated to mark the disease grouping step as completed and the tissue label mapping step as running for the processed accession codes, and a Command with the updated state is returned.

    Args:
        state (HarmonizationSubgraphState): The current state of the harmonization subgraph
        config (RunnableConfig): The configuration for the runnable, which may include parameters for the harmonization process.

    Returns:
        Command: A Command object containing the updates to the state after finalizing the disease harmonization metadata
    """
    accession_codes = get_accession_codes(state)
    if check_step_completion("group_disease_labels", state.datasets, accession_codes):
        return Command(
            update={
                "main_messages": [update_harmonization_progress_tracker(state)],
                "messages": [update_harmonization_progress_tracker(state)],
            }
        )
    running_accession_codes = sorted(
        [
            accession_code
            for accession_code in accession_codes
            if state.datasets[accession_code].steps["group_disease_labels"].status in {"running", "not_started"}
        ]
    )
    return_dict = {
        "config": state.config.model_dump(),
        "datasets": {accession_code: state.datasets[accession_code].model_dump() for accession_code in running_accession_codes},
    }
    approved_by_accession = {}
    for accession_code in running_accession_codes:
        approved = _get_approved_results("disease", accession_code, state.config.artifacts)
        if approved is None or not approved.mappings:
            return_dict["datasets"][accession_code]["steps"]["group_disease_labels"]["status"] = "canceled"
            continue
        approved_by_accession[accession_code] = approved
    if not approved_by_accession:
        return_dict["messages"] = [update_harmonization_progress_tracker(state)]
        return_dict["main_messages"] = [update_harmonization_progress_tracker(state)]
        return Command(update=return_dict)

    approved_group_mapping = _get_approved_results("disease_group", None, state.config.artifacts)
    if approved_group_mapping is None or not approved_group_mapping.mappings:
        for accession_code in approved_by_accession:
            return_dict["datasets"][accession_code]["steps"]["group_disease_labels"]["status"] = "canceled"
        return_dict["messages"] = [update_harmonization_progress_tracker(state)]
        return_dict["main_messages"] = [update_harmonization_progress_tracker(state)]
        return Command(update=return_dict)
    group_by_term = {mapping.source_label: mapping for mapping in approved_group_mapping.mappings}

    artifacts = []
    for accession_code, approved in approved_by_accession.items():
        rows = []
        for mapping in approved.mappings:
            group_mapping = group_by_term.get(mapping.standardized_term)
            rows.append(
                {
                    "original_label": mapping.source_label,
                    "harmonized_label": mapping.standardized_term,
                    "harmonized_group_label": group_mapping.standardized_term if group_mapping is not None else "",
                    "ontology_id": mapping.ontology_id,
                    "match_type": mapping.match_type,
                    "review_status": mapping.review_status,
                    "reviewer_notes": mapping.reviewer_notes,
                    "group_ontology_id": group_mapping.ontology_id if group_mapping is not None else None,
                    "group_match_type": group_mapping.match_type if group_mapping is not None else None,
                    "group_review_status": group_mapping.review_status if group_mapping is not None else None,
                    "group_reviewer_notes": group_mapping.reviewer_notes if group_mapping is not None else None,
                }
            )
        harmonization_result_df = pd.DataFrame(rows)
        harmonization_result_path = os.path.join(state.datasets[accession_code].output_dir, "disease_harmonization_metadata.csv")
        harmonization_result_df.to_csv(harmonization_result_path, index=True)
        disease_sha = compute_sha256(harmonization_result_path, is_path=True)
        disease_bytes = os.path.getsize(harmonization_result_path)
        artifacts.append(
            ArtifactRef.model_validate(
                {
                    "accession_code": accession_code,
                    "path": harmonization_result_path,
                    "kind": "disease_harmonization_mapping",
                    "sha256": disease_sha,
                    "bytes": disease_bytes,
                    "created_at": datetime.now(UTC).isoformat(),
                }
            )
        )
        deps: Deps = config["configurable"].get("deps")  # type: ignore[assignment]  # ty: ignore
        if deps is not None and deps.provenance is not None:
            prov = deps.get_provenance(config["configurable"]["thread_id"])
            if prov is not None:
                prov.emit_artifact_written(
                    artifact_kind="disease_harmonization_mapping",
                    artifact_path=harmonization_result_path,
                    artifact_sha256=disease_sha,
                    artifact_bytes=disease_bytes,
                    accession_code=accession_code,
                    step="group_disease_labels",
                )
        return_dict["datasets"][accession_code]["steps"]["group_disease_labels"]["status"] = "completed"
        return_dict["datasets"][accession_code]["steps"]["map_tissue_labels_to_ontology"]["status"] = "running"
    return_dict["config"]["artifacts"] = consolidate_artifacts([ArtifactRef.model_validate(a) for a in return_dict["config"]["artifacts"]], artifacts)
    return_dict["messages"] = [update_harmonization_progress_tracker(state)]
    return_dict["main_messages"] = [update_harmonization_progress_tracker(state)]
    return Command(update=return_dict)


async def tissue_harmonization_node(state: HarmonizationSubgraphState, config: RunnableConfig):
    """
    Performs tissue label harmonization for the datasets in the given state and configuration. The function first checks if the tissue label mapping step has already been completed for all datasets in the state. If it has, it returns a Command with an update that includes messages to update the harmonization progress tracker. If not, it identifies the accession codes for which the tissue label mapping step is still running or not started, and retrieves the harmonization results for those accession codes. It then extracts the harmonized tissue labels from the harmonization results and calls the _harmonize_ontology_labels helper function to perform tissue label harmonization. The resulting harmonized labels are saved as JSON artifacts. The state is updated to mark the tissue label mapping step as completed for the processed accession codes, and a Command with the updated state is returned.

    Args:
        state (HarmonizationSubgraphState): The current state of the harmonization subgraph
        config (RunnableConfig): The configuration for the runnable, which may include parameters for the harmonization process.

    Returns:
        Command: A Command object containing the updates to the state after performing tissue label harmonization.
    """
    accession_codes = get_accession_codes(state)
    if check_step_completion("map_tissue_labels_to_ontology", state.datasets, accession_codes):
        return Command(
            update={
                "main_messages": [update_harmonization_progress_tracker(state)],
                "messages": [update_harmonization_progress_tracker(state)],
            }
        )
    running_accession_codes = sorted(
        [
            accession_code
            for accession_code in accession_codes
            if state.datasets[accession_code].steps["map_tissue_labels_to_ontology"].status in {"running", "not_started"}
        ]
    )
    accession_code = running_accession_codes.pop(0)

    return_dict = {
        "config": state.config.model_dump(),
        "datasets": {accession_code: state.datasets[accession_code].model_dump()},
    }
    metadata_cache = _get_metadata_cache(accession_code, state.config.artifacts)
    sample_metadata = _get_sample_metadata(accession_code, state.config.artifacts)
    extraction_protocol = _get_extraction_protocol(accession_code, state.config.artifacts)
    if extraction_protocol["tissue"]["status"] == "missing":
        return_dict["datasets"][accession_code]["steps"]["map_tissue_labels_to_ontology"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["review_tissue_labels"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["group_tissue_labels"]["status"] = "canceled"
        return Command(update=return_dict)
    elif extraction_protocol["tissue"]["extraction"]["field_name"] == "default":
        return_dict["datasets"][accession_code]["steps"]["map_tissue_labels_to_ontology"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["review_tissue_labels"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["group_tissue_labels"]["status"] = "canceled"
        return Command(update=return_dict)

    cached_entry = _try_load_decision_cache_entry(
        state,
        config,
        concept="tissue",
        accession_code=accession_code,
        field_name=extraction_protocol["tissue"]["extraction"]["field_name"],
        source_labels=_decision_cache_source_labels("tissue", sample_metadata, extraction_protocol),
    )
    if cached_entry is not None and cached_entry.guessed is not None:
        _emit_decision_cache_hit(config, concept="tissue", accession_code=accession_code, entry=cached_entry)
        guessed_tissue_labels = cached_entry.guessed
        harmonized_tissue_labels = cached_entry.selection
        tissue_candidates = _cached_candidates_as_dict(cached_entry)
    else:
        guessed_tissue_labels, tissue_candidates, harmonized_tissue_labels = await _harmonize_ontology_labels(
            metadata_cache,
            extraction_protocol,
            sample_metadata,  # type: ignore
            config,
            ontology="uberon",
            column_name="Tissue",
        )
    return_dict["_current_step"] = "map_tissue_labels_to_ontology"
    _save_artifact_pair(
        return_dict,
        accession_code,
        guessed_tissue_labels,
        harmonized_tissue_labels,
        "tissue",
        state.datasets[accession_code].output_dir,
        config=config,
        candidates=tissue_candidates,
    )

    return_dict["datasets"][accession_code]["steps"]["map_tissue_labels_to_ontology"]["status"] = "completed"
    return_dict["datasets"][accession_code]["steps"]["review_tissue_labels"]["status"] = "running"
    return_dict["messages"] = [update_harmonization_progress_tracker(state)]
    return_dict["main_messages"] = [update_harmonization_progress_tracker(state)]
    return Command(update=return_dict)


async def tissue_group_mapping_node(state: HarmonizationSubgraphState, config: RunnableConfig):
    """
    Performs higher level tissue group label mapping for the datasets in the given state and configuration. The function first checks if the tissue group mapping step has already been completed for all datasets in the state. If it has, it returns a Command with an update that includes messages to update the harmonization progress tracker. If not, it identifies the accession codes for which the tissue group mapping step is still running or not started, and retrieves the human-approved tissue mappings for those accession codes. It then extracts the harmonized tissue labels from the approved mappings and calls the _harmonize_ontology_group_labels helper function to perform higher level tissue label mapping. The resulting group guess, selection, and candidates are persisted as concept-level artifacts so the subsequent human review can gate them before the finalized CSV is written. The state is updated to mark the tissue group mapping step as completed and the tissue group review step as running for the processed accession codes, and a Command with the updated state is returned.

    Args:
        state (HarmonizationSubgraphState): The current state of the harmonization subgraph
        config (RunnableConfig): The configuration for the runnable, which may include parameters for the harmonization process.

    Returns:
        Command: A Command object containing the updates to the state after performing higher level tissue group label mapping
    """
    accession_codes = get_accession_codes(state)
    if check_step_completion("map_tissue_group_labels", state.datasets, accession_codes):
        return Command(
            update={
                "main_messages": [update_harmonization_progress_tracker(state)],
                "messages": [update_harmonization_progress_tracker(state)],
            }
        )
    running_accession_codes = sorted(
        [
            accession_code
            for accession_code in accession_codes
            if state.datasets[accession_code].steps["map_tissue_group_labels"].status in {"running", "not_started"}
        ]
    )
    return_dict = {
        "config": state.config.model_dump(),
        "datasets": {accession_code: state.datasets[accession_code].model_dump() for accession_code in running_accession_codes},
    }
    approved_by_accession = {}
    for accession_code in running_accession_codes:
        approved = _get_approved_results("tissue", accession_code, state.config.artifacts)
        if approved is None or not approved.mappings:
            return_dict["datasets"][accession_code]["steps"]["map_tissue_group_labels"]["status"] = "canceled"
            return_dict["datasets"][accession_code]["steps"]["review_tissue_group_labels"]["status"] = "canceled"
            return_dict["datasets"][accession_code]["steps"]["group_tissue_labels"]["status"] = "canceled"
            continue
        approved_by_accession[accession_code] = approved
    if not approved_by_accession:
        return_dict["messages"] = [update_harmonization_progress_tracker(state)]
        return_dict["main_messages"] = [update_harmonization_progress_tracker(state)]
        return Command(update=return_dict)

    harmonized_labels = sorted({m.standardized_term for approved in approved_by_accession.values() for m in approved.mappings})

    (
        granular_to_coarse_tissue_label_mapping,
        tissue_group_candidates,
        tissue_group_harmonization_mapping,
    ) = await _harmonize_ontology_group_labels(harmonized_labels, config, ontology="uberon")

    return_dict["_current_step"] = "map_tissue_group_labels"
    _save_artifact_pair(
        return_dict,
        None,
        granular_to_coarse_tissue_label_mapping,
        tissue_group_harmonization_mapping,
        "tissue_group",
        state.config.output_root,
        config=config,
        candidates=tissue_group_candidates,
    )
    for accession_code in approved_by_accession:
        return_dict["datasets"][accession_code]["steps"]["map_tissue_group_labels"]["status"] = "completed"
        return_dict["datasets"][accession_code]["steps"]["review_tissue_group_labels"]["status"] = "running"
    return_dict["messages"] = [update_harmonization_progress_tracker(state)]
    return_dict["main_messages"] = [update_harmonization_progress_tracker(state)]
    return Command(update=return_dict)


async def higher_level_tissue_mapping_node(state: HarmonizationSubgraphState, config: RunnableConfig):
    """
    Finalizes the tissue harmonization metadata table for the datasets in the given state and configuration. The function first checks if the tissue grouping step has already been completed for all datasets in the state. If it has, it returns a Command with an update that includes messages to update the harmonization progress tracker. If not, it identifies the accession codes for which the tissue grouping step is still running or not started, and retrieves the human-approved tissue mappings for those accession codes along with the human-approved concept-level tissue group mapping. The approved mappings are joined per dataset into a mapping from raw tissue labels to harmonized group labels, including the granular and group review provenance columns, which is saved as a CSV artifact. The state is updated to mark the tissue grouping step as completed and the cell type label mapping step as running for the processed accession codes, and a Command with the updated state is returned.

    Args:
        state (HarmonizationSubgraphState): The current state of the harmonization subgraph
        config (RunnableConfig): The configuration for the runnable, which may include parameters for the harmonization process.

    Returns:
        Command: A Command object containing the updates to the state after finalizing the tissue harmonization metadata
    """
    accession_codes = get_accession_codes(state)
    if check_step_completion("group_tissue_labels", state.datasets, accession_codes):
        return Command(
            update={
                "main_messages": [update_harmonization_progress_tracker(state)],
                "messages": [update_harmonization_progress_tracker(state)],
            }
        )
    running_accession_codes = sorted(
        [
            accession_code
            for accession_code in accession_codes
            if state.datasets[accession_code].steps["group_tissue_labels"].status in {"running", "not_started"}
        ]
    )
    return_dict = {
        "config": state.config.model_dump(),
        "datasets": {accession_code: state.datasets[accession_code].model_dump() for accession_code in running_accession_codes},
    }
    approved_by_accession = {}
    for accession_code in running_accession_codes:
        approved = _get_approved_results("tissue", accession_code, state.config.artifacts)
        if approved is None or not approved.mappings:
            return_dict["datasets"][accession_code]["steps"]["group_tissue_labels"]["status"] = "canceled"
            continue
        approved_by_accession[accession_code] = approved
    if not approved_by_accession:
        return_dict["messages"] = [update_harmonization_progress_tracker(state)]
        return_dict["main_messages"] = [update_harmonization_progress_tracker(state)]
        return Command(update=return_dict)

    approved_group_mapping = _get_approved_results("tissue_group", None, state.config.artifacts)
    if approved_group_mapping is None or not approved_group_mapping.mappings:
        for accession_code in approved_by_accession:
            return_dict["datasets"][accession_code]["steps"]["group_tissue_labels"]["status"] = "canceled"
        return_dict["messages"] = [update_harmonization_progress_tracker(state)]
        return_dict["main_messages"] = [update_harmonization_progress_tracker(state)]
        return Command(update=return_dict)
    group_by_term = {mapping.source_label: mapping for mapping in approved_group_mapping.mappings}

    artifacts = []
    for accession_code, approved in approved_by_accession.items():
        rows = []
        for mapping in approved.mappings:
            group_mapping = group_by_term.get(mapping.standardized_term)
            rows.append(
                {
                    "original_label": mapping.source_label,
                    "harmonized_label": mapping.standardized_term,
                    "harmonized_group_label": group_mapping.standardized_term if group_mapping is not None else "",
                    "ontology_id": mapping.ontology_id,
                    "match_type": mapping.match_type,
                    "review_status": mapping.review_status,
                    "reviewer_notes": mapping.reviewer_notes,
                    "group_ontology_id": group_mapping.ontology_id if group_mapping is not None else None,
                    "group_match_type": group_mapping.match_type if group_mapping is not None else None,
                    "group_review_status": group_mapping.review_status if group_mapping is not None else None,
                    "group_reviewer_notes": group_mapping.reviewer_notes if group_mapping is not None else None,
                }
            )
        harmonization_result_df = pd.DataFrame(rows)
        harmonization_result_path = os.path.join(state.datasets[accession_code].output_dir, "tissue_harmonization_metadata.csv")
        harmonization_result_df.to_csv(harmonization_result_path, index=True)
        tissue_sha = compute_sha256(harmonization_result_path, is_path=True)
        tissue_bytes = os.path.getsize(harmonization_result_path)
        artifacts.append(
            ArtifactRef.model_validate(
                {
                    "accession_code": accession_code,
                    "path": harmonization_result_path,
                    "kind": "tissue_harmonization_mapping",
                    "sha256": tissue_sha,
                    "bytes": tissue_bytes,
                    "created_at": datetime.now(UTC).isoformat(),
                }
            )
        )
        deps: Deps = config["configurable"].get("deps")  # type: ignore[assignment]  # ty: ignore
        if deps is not None and deps.provenance is not None:
            prov = deps.get_provenance(config["configurable"]["thread_id"])
            if prov is not None:
                prov.emit_artifact_written(
                    artifact_kind="tissue_harmonization_mapping",
                    artifact_path=harmonization_result_path,
                    artifact_sha256=tissue_sha,
                    artifact_bytes=tissue_bytes,
                    accession_code=accession_code,
                    step="group_tissue_labels",
                )
        return_dict["datasets"][accession_code]["steps"]["group_tissue_labels"]["status"] = "completed"
        return_dict["datasets"][accession_code]["steps"]["map_cell_type_labels_to_ontology"]["status"] = "running"
    return_dict["config"]["artifacts"] = consolidate_artifacts([ArtifactRef.model_validate(a) for a in return_dict["config"]["artifacts"]], artifacts)
    return_dict["messages"] = [update_harmonization_progress_tracker(state)]
    return_dict["main_messages"] = [update_harmonization_progress_tracker(state)]
    return Command(update=return_dict)


async def cell_type_harmonization_node(state: HarmonizationSubgraphState, config: RunnableConfig):
    """
    Performs cell type label harmonization for the datasets in the given state and configuration. The function first checks if the cell type label mapping step has already been completed for all datasets in the state. If it has, it returns a Command with an update that includes messages to update the harmonization progress tracker. If not, it identifies the accession codes for which the cell type label mapping step is still running or not started, and retrieves the harmonization results for those accession codes. It then extracts the harmonized cell type labels from the harmonization results and calls the _harmonize_ontology_labels helper function to perform cell type label harmonization. The resulting harmonized labels are saved as JSON artifacts. The state is updated to mark the cell type label mapping step as completed for the processed accession codes, and a Command with the updated state is returned.

    Args:
        state (HarmonizationSubgraphState): The current state of the harmonization subgraph
        config (RunnableConfig): The configuration for the runnable, which may include parameters for the harmonization process.

    Returns:
        Command: A Command object containing the updates to the state after performing cell type label harmonization
    """
    accession_codes = get_accession_codes(state)
    if check_step_completion("map_cell_type_labels_to_ontology", state.datasets, accession_codes):
        return Command(
            update={
                "main_messages": [update_harmonization_progress_tracker(state)],
                "messages": [update_harmonization_progress_tracker(state)],
            }
        )
    running_accession_codes = sorted(
        [
            accession_code
            for accession_code in accession_codes
            if state.datasets[accession_code].steps["map_cell_type_labels_to_ontology"].status in {"running", "not_started"}
        ]
    )
    accession_code = running_accession_codes.pop(0)

    return_dict = {
        "config": state.config.model_dump(),
        "datasets": {accession_code: state.datasets[accession_code].model_dump()},
    }
    metadata_cache = _get_metadata_cache(accession_code, state.config.artifacts)
    sample_metadata = _get_sample_metadata(accession_code, state.config.artifacts)
    extraction_protocol = _get_extraction_protocol(accession_code, state.config.artifacts)
    if extraction_protocol["cell_type"]["status"] == "missing":
        return_dict["datasets"][accession_code]["steps"]["map_cell_type_labels_to_ontology"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["review_cell_type_labels"]["status"] = "canceled"
        return Command(update=return_dict)
    cached_entry = _try_load_decision_cache_entry(
        state,
        config,
        concept="cell_type",
        accession_code=accession_code,
        field_name=extraction_protocol["cell_type"]["extraction"]["field_name"],
        source_labels=_decision_cache_source_labels("cell_type", sample_metadata, extraction_protocol),
    )
    if cached_entry is not None and cached_entry.guessed is not None:
        _emit_decision_cache_hit(config, concept="cell_type", accession_code=accession_code, entry=cached_entry)
        guessed_cell_type_labels = cached_entry.guessed
        harmonized_cell_type_labels = cached_entry.selection
        cell_type_candidates = _cached_candidates_as_dict(cached_entry)
    else:
        guessed_cell_type_labels, cell_type_candidates, harmonized_cell_type_labels = await _harmonize_ontology_labels(
            metadata_cache,
            extraction_protocol,
            sample_metadata,  # type: ignore
            config,
            ontology="cl",
            column_name="Cell_Type",
        )
    return_dict["_current_step"] = "map_cell_type_labels_to_ontology"
    _save_artifact_pair(
        return_dict,
        accession_code,
        guessed_cell_type_labels,
        harmonized_cell_type_labels,
        "cell_type",
        state.datasets[accession_code].output_dir,
        config=config,
        candidates=cell_type_candidates,
    )
    return_dict["datasets"][accession_code]["steps"]["map_cell_type_labels_to_ontology"]["status"] = "completed"
    return_dict["datasets"][accession_code]["steps"]["review_cell_type_labels"]["status"] = "running"
    return_dict["messages"] = [update_harmonization_progress_tracker(state)]
    return_dict["main_messages"] = [update_harmonization_progress_tracker(state)]
    return Command(update=return_dict)


async def sex_harmonization_node(state: HarmonizationSubgraphState, config: RunnableConfig):
    """
    Performs sex label harmonization for the datasets in the given state and configuration. The function first checks if the sex harmonization step has already been completed for all datasets in the state. If it has, it returns a Command with an update that includes messages to update the harmonization progress tracker. If not, it identifies the accession codes for which the sex harmonization step is still running or not started, and retrieves the metadata cache, sample metadata, and extraction protocol for one of those accession codes. If any of these are missing, or if the extraction protocol indicates that sex is missing, the function updates the state to mark the sex harmonization step as canceled for that accession code and returns a Command with the updated state. If the necessary information is available, the function calls the _harmonize_sex_labels helper function to perform sex label harmonization. The resulting harmonized labels are saved as a JSON artifact, and the state is updated to mark the sex harmonization step as completed for the processed accession code. Finally, a Command with the updated state is returned.

    Args:
        state (HarmonizationSubgraphState): The current state of the harmonization subgraph
        config (RunnableConfig): The configuration for the runnable, which may include parameters for the harmonization process.

    Returns:
        Command: A Command object containing the updates to the state after performing sex label harmonization
    """
    accession_codes = get_accession_codes(state)
    if check_step_completion("harmonize_sex_labels", state.datasets, accession_codes):
        return Command(
            update={
                "main_messages": [update_harmonization_progress_tracker(state)],
                "messages": [update_harmonization_progress_tracker(state)],
            }
        )
    running_accession_codes = sorted(
        [
            accession_code
            for accession_code in accession_codes
            if state.datasets[accession_code].steps["harmonize_sex_labels"].status in {"running", "not_started"}
        ]
    )
    accession_code = running_accession_codes.pop(0)
    harmonization_dir = os.path.join(state.datasets[accession_code].output_dir, "harmonization")

    return_dict = {
        "config": state.config.model_dump(),
        "datasets": {accession_code: state.datasets[accession_code].model_dump()},
    }
    metadata_cache = _get_metadata_cache(accession_code, state.config.artifacts)
    sample_metadata = _get_sample_metadata(accession_code, state.config.artifacts)
    extraction_protocol = _get_extraction_protocol(accession_code, state.config.artifacts)
    if extraction_protocol["sex"]["status"] == "missing":
        return_dict["datasets"][accession_code]["steps"]["harmonize_sex_labels"]["status"] = "canceled"
        return_dict["datasets"][accession_code]["steps"]["review_sex_labels"]["status"] = "canceled"
        return Command(update=return_dict)
    cached_entry = _try_load_decision_cache_entry(
        state,
        config,
        concept="sex",
        accession_code=accession_code,
        field_name=extraction_protocol["sex"]["extraction"]["field_name"],
        source_labels=_decision_cache_source_labels("sex", sample_metadata, extraction_protocol),
    )
    if cached_entry is not None:
        _emit_decision_cache_hit(config, concept="sex", accession_code=accession_code, entry=cached_entry)
        harmonized_sex_labels = cached_entry.selection
    else:
        _, _, harmonized_sex_labels = await _harmonize_sex_labels(
            metadata_cache,
            extraction_protocol,
            sample_metadata,  # type: ignore
            config,
        )
    artifacts = []
    harmonized_sex_labels_path = os.path.join(harmonization_dir, "harmonized_sex_labels.json")
    with open(harmonized_sex_labels_path, "w") as f:
        json.dump(harmonized_sex_labels.model_dump(), f, indent=2)
    sex_sha = compute_sha256(harmonized_sex_labels_path, is_path=True)
    sex_bytes = os.path.getsize(harmonized_sex_labels_path)
    artifacts.append(
        ArtifactRef.model_validate(
            {
                "accession_code": accession_code,
                "path": harmonized_sex_labels_path,
                "kind": "sex_label_harmonization",
                "sha256": sex_sha,
                "bytes": sex_bytes,
                "created_at": datetime.now(UTC).isoformat(),
            }
        )
    )
    deps: Deps = config["configurable"].get("deps")  # type: ignore[assignment]  # ty: ignore
    if deps is not None and deps.provenance is not None:
        prov = deps.get_provenance(config["configurable"]["thread_id"])
        if prov is not None:
            prov.emit_artifact_written(
                artifact_kind="sex_label_harmonization",
                artifact_path=harmonized_sex_labels_path,
                artifact_sha256=sex_sha,
                artifact_bytes=sex_bytes,
                accession_code=accession_code,
                step="harmonize_sex_labels",
            )
    return_dict["config"]["artifacts"] = consolidate_artifacts([ArtifactRef.model_validate(a) for a in return_dict["config"]["artifacts"]], artifacts)
    return_dict["datasets"][accession_code]["steps"]["harmonize_sex_labels"]["status"] = "completed"
    return_dict["datasets"][accession_code]["steps"]["review_sex_labels"]["status"] = "running"
    return_dict["messages"] = [update_harmonization_progress_tracker(state)]
    return_dict["main_messages"] = [update_harmonization_progress_tracker(state)]
    return Command(update=return_dict)


class _ReviewConceptConfig(TypedDict):
    """Typed shape for a concept's human-review configuration."""

    review_step: str
    protocol_key: str
    column_name: str
    has_guesses: bool
    cancel_next_with_review: bool
    title: str
    description: str
    interrupt_content: str


_REVIEW_CONCEPT_CONFIGS: dict[str, _ReviewConceptConfig] = {
    "disease": {
        "review_step": "review_disease_labels",
        "protocol_key": "disease_status",
        "column_name": "Disease_Status",
        "has_guesses": True,
        "cancel_next_with_review": True,
        "title": "Disease Label Harmonization Review",
        "description": (
            "Approve each proposed disease label harmonization or override errors before "
            "they enter the curated dataset. Every row defaults to approved."
        ),
        "interrupt_content": (
            "I have proposed disease label harmonizations for the dataset(s) below. "
            "Please review each mapping before it is finalized. You can approve every "
            "mapping as-is, or override any mapping with a corrected standardized term."
        ),
    },
    "tissue": {
        "review_step": "review_tissue_labels",
        "protocol_key": "tissue",
        "column_name": "Tissue",
        "has_guesses": True,
        "cancel_next_with_review": True,
        "title": "Tissue Label Harmonization Review",
        "description": (
            "Approve each proposed tissue label harmonization or override errors before "
            "they enter the curated dataset. Every row defaults to approved."
        ),
        "interrupt_content": (
            "I have proposed tissue label harmonizations for the dataset(s) below. "
            "Please review each mapping before it is finalized. You can approve every "
            "mapping as-is, or override any mapping with a corrected standardized term."
        ),
    },
    "cell_type": {
        "review_step": "review_cell_type_labels",
        "protocol_key": "cell_type",
        "column_name": "Cell_Type",
        "has_guesses": True,
        "cancel_next_with_review": False,
        "title": "Cell Type Label Harmonization Review",
        "description": (
            "Approve each proposed cell type label harmonization or override errors "
            "before they enter the curated dataset. Every row defaults to approved."
        ),
        "interrupt_content": (
            "I have proposed cell type label harmonizations for the dataset(s) below. "
            "Please review each mapping before it is finalized. You can approve every "
            "mapping as-is, or override any mapping with a corrected standardized term."
        ),
    },
    "sex": {
        "review_step": "review_sex_labels",
        "protocol_key": "sex",
        "column_name": "Sex",
        "has_guesses": False,
        "cancel_next_with_review": False,
        "title": "Sex Label Harmonization Review",
        "description": (
            "Approve each proposed sex label harmonization or override errors before they enter the curated dataset. Every row defaults to approved."
        ),
        "interrupt_content": (
            "I have proposed sex label harmonizations for the dataset(s) below. "
            "Please review each mapping before it is finalized. You can approve every "
            "mapping as-is, or override any mapping with a corrected harmonized value."
        ),
    },
}

SEX_REVIEW_CANDIDATES = ["Male", "Female", "Unknown/Other"]


def _build_review_id(state: HarmonizationSubgraphState, concept: str, accession_codes: list[str]) -> str:
    """Build a deterministic review card id stable across interrupt and resume.

    Args:
        state: The current state of the harmonization subgraph.
        concept: The concept being reviewed (e.g. "disease").
        accession_codes: The accession codes included in the review.

    Returns:
        A deterministic SHA-256 hash identifying the review card.
    """
    m = hashlib.sha256()
    m.update(state.run_id.encode("utf-8"))
    m.update(concept.encode("utf-8"))
    for accession_code in accession_codes:
        m.update(accession_code.encode("utf-8"))
    return m.hexdigest()


def _get_review_field_name(extraction_protocol: dict | None, protocol_key: str) -> str:
    """Resolve the native metadata field name for a review concept.

    Args:
        extraction_protocol: The extraction protocol dict for a dataset, or None.
        protocol_key: The protocol key of the concept (e.g. "disease_status").

    Returns:
        The native field name when available, otherwise the protocol key.
    """
    if extraction_protocol is not None:
        protocol_entry = extraction_protocol.get(protocol_key)
        if isinstance(protocol_entry, dict):
            extraction = protocol_entry.get("extraction")
            if isinstance(extraction, dict):
                field_name = extraction.get("field_name")
                if field_name:
                    return field_name
    return protocol_key


def _submission_matches_items(submission: HarmonizationReviewSubmission, items: list[HarmonizationReviewItem]) -> bool:
    """Return True when at least one submitted decision targets a pending review item.

    Guards against resuming a pending review with decisions from a different card
    (e.g., a stale resubmission), which would otherwise silently default-approve
    every pending item.

    Args:
        submission: The parsed human review submission.
        items: The pending review items.

    Returns:
        True when any submitted decision's source label matches a pending item.
    """
    item_source_labels = {item.source_label for item in items}
    return any(decision.source_label in item_source_labels for decision in submission.decisions)


async def _harmonization_review_node_impl(
    state: HarmonizationSubgraphState,
    config: RunnableConfig,
    *,
    concept: str,
    next_step: str | None,
) -> Command:
    """Pause for human review of a concept's proposed label harmonizations.

    Loads the guess and ontology selection artifacts for every accession with a pending
    review, builds the review items via the harmonization tools, and interrupts with a
    review card the user must approve or override. On resume, the submitted decisions are
    validated, applied via the tools, saved as approved artifacts, and the workflow
    continues to the next step.

    Args:
        state: The current state of the harmonization subgraph.
        config: The configuration for the runnable.
        concept: The concept being reviewed (disease, tissue, cell_type, or sex).
        next_step: The step to mark running once review completes, or None.

    Returns:
        A Command object containing the updates to the state after the review.
    """
    cfg = _REVIEW_CONCEPT_CONFIGS[concept]
    review_step = cfg["review_step"]
    accession_codes = get_accession_codes(state)
    if check_step_completion(review_step, state.datasets, accession_codes):
        return Command(
            update={
                "main_messages": [update_harmonization_progress_tracker(state)],
                "messages": [update_harmonization_progress_tracker(state)],
            }
        )
    running_accession_codes = sorted(
        [
            accession_code
            for accession_code in accession_codes
            if state.datasets[accession_code].steps[review_step].status in {"running", "not_started"}
        ]
    )
    return_dict = {
        "config": state.config.model_dump(),
        "datasets": {accession_code: state.datasets[accession_code].model_dump() for accession_code in running_accession_codes},
    }

    items: list[HarmonizationReviewItem] = []
    item_accessions: list[str] = []
    items_by_accession: dict[str, list[HarmonizationReviewItem]] = {}
    review_context_by_accession: dict[str, dict] = {}
    for accession_code in running_accession_codes:
        # Only a genuinely missing artifact cancels the review; a present-but-
        # unloadable artifact indicates a data contract failure and must fail
        # loudly instead of silently skipping the human review.
        if _find_artifact_by_kind(accession_code, f"{concept}_label_harmonization", state.config.artifacts) is None:
            return_dict["datasets"][accession_code]["steps"][review_step]["status"] = "canceled"
            if next_step is not None and cfg["cancel_next_with_review"]:
                return_dict["datasets"][accession_code]["steps"][next_step]["status"] = "canceled"
            continue
        selection = _get_harmonization_results(concept, accession_code, state.config.artifacts)
        guessed = None
        if cfg["has_guesses"]:
            try:
                guessed = _get_guess_results(concept, accession_code, state.config.artifacts)
            except ValueError:
                guessed = None
        candidates = _get_candidates_results(concept, accession_code, state.config.artifacts)
        if concept == "sex":
            candidates = {mapping.source_label: [{"label": value, "id": None} for value in SEX_REVIEW_CANDIDATES] for mapping in selection.mappings}
        extraction_protocol = _get_extraction_protocol(accession_code, state.config.artifacts)
        field_name = _get_review_field_name(extraction_protocol, cfg["protocol_key"])
        sample_metadata = _get_sample_metadata(accession_code, state.config.artifacts)
        labels = _decision_cache_source_labels(concept, sample_metadata, extraction_protocol) or None
        accession_items = build_harmonization_review_items(
            accession_code=accession_code,
            field_name=field_name,
            selection=selection,
            guessed=guessed,
            candidates=candidates,
        )
        items.extend(accession_items)
        items_by_accession[accession_code] = accession_items
        item_accessions.append(accession_code)
        review_context_by_accession[accession_code] = {
            "selection": selection,
            "guessed": guessed,
            "candidates": candidates,
            "field_name": field_name,
            "labels": labels,
        }

    if not items:
        return_dict["messages"] = [update_harmonization_progress_tracker(state)]
        return_dict["main_messages"] = [update_harmonization_progress_tracker(state)]
        return Command(update=return_dict)

    prefill_decisions: list[dict] = []
    for accession_code in item_accessions:
        review_context = review_context_by_accession[accession_code]
        if review_context["labels"] is None:
            continue
        cached_entry = _try_load_decision_cache_entry(
            state,
            config,
            concept=concept,
            accession_code=accession_code,
            field_name=review_context["field_name"],
            source_labels=review_context["labels"],
        )
        if cached_entry is not None:
            prefill_decisions.extend(decision.model_dump() for decision in cached_entry.decisions)

    review_id = _build_review_id(state, concept, item_accessions)
    description = cfg["description"]
    if prefill_decisions:
        description = (
            description
            + " Decisions are pre-filled from your previous review of this dataset with the same model; confirm or adjust them, then submit."
        )
    payload = {
        "id": review_id,
        "title": cfg["title"],
        "description": description,
        "items": [item.model_dump() for item in items],
        "actions": [{"id": "submit", "label": "Submit review"}],
    }
    if prefill_decisions:
        payload["decisions"] = prefill_decisions
    tool_message = ToolMessage(
        id=review_id,
        content=cfg["interrupt_content"],
        tool_call_id=review_id,
        artifact=payload,
        additional_kwargs={
            "name": "harmonizationReview",
            "created_at": datetime.now(UTC).isoformat(),
        },
    )

    deps: Deps | None = config["configurable"].get("deps")  # type: ignore[assignment]
    if deps is not None and deps.provenance is not None:
        prov = deps.get_provenance(config["configurable"]["thread_id"])
        if prov is not None:
            for accession_code in item_accessions:
                prov.emit_harmonization_review_requested(
                    concept=concept,
                    accession_code=accession_code,
                    num_items=len(items_by_accession[accession_code]),
                    step=review_step,
                )

    selection = interrupt(tool_message.model_dump())
    attempts = 0
    while True:
        try:
            submission_data = selection.get("data", {}) if isinstance(selection, dict) else {}
            submission = HarmonizationReviewSubmission.model_validate(submission_data)
            if not _submission_matches_items(submission, items):
                raise ValueError("submitted decisions do not match any pending review items")
            break
        except (ValidationError, ValueError):
            attempts += 1
            if attempts >= 3:
                raise
            selection = interrupt(tool_message.model_dump())

    return_dict["_current_step"] = review_step
    for accession_code in item_accessions:
        accession_items = items_by_accession[accession_code]
        accession_decisions = [d for d in submission.decisions if d.accession_code == accession_code]
        approved = apply_harmonization_review_decisions(accession_items, accession_decisions)
        _save_approved_artifact(
            return_dict,
            accession_code,
            approved,
            concept,
            state.datasets[accession_code].output_dir,
            config=config,
        )
        return_dict["datasets"][accession_code]["steps"][review_step]["status"] = "completed"
        if next_step is not None:
            return_dict["datasets"][accession_code]["steps"][next_step]["status"] = "running"
        if deps is not None and deps.provenance is not None:
            prov = deps.get_provenance(config["configurable"]["thread_id"])
            if prov is not None:
                for mapping in approved.mappings:
                    prov.emit_harmonization_decision_applied(
                        concept=concept,
                        accession_code=accession_code,
                        source_label=mapping.source_label,
                        decision=mapping.review_status,
                        final_term=mapping.standardized_term,
                        ontology_id=mapping.ontology_id,
                        step=review_step,
                    )
        _save_decision_cache_entry(
            state,
            config,
            concept=concept,
            accession_code=accession_code,
            review_context=review_context_by_accession[accession_code],
            approved=approved,
            decisions=accession_decisions,
        )

    return_dict["messages"] = [update_harmonization_progress_tracker(state)]
    return_dict["main_messages"] = [update_harmonization_progress_tracker(state)]
    return Command(update=return_dict)


async def disease_harmonization_review_node(state: HarmonizationSubgraphState, config: RunnableConfig):
    """Pause for human review of the proposed disease label harmonizations.

    Args:
        state (HarmonizationSubgraphState): The current state of the harmonization subgraph.
        config (RunnableConfig): The configuration for the runnable.

    Returns:
        Command: A Command object containing the updates to the state after the review.
    """
    return await _harmonization_review_node_impl(state, config, concept="disease", next_step="map_disease_group_labels")


async def tissue_harmonization_review_node(state: HarmonizationSubgraphState, config: RunnableConfig):
    """Pause for human review of the proposed tissue label harmonizations.

    Args:
        state (HarmonizationSubgraphState): The current state of the harmonization subgraph.
        config (RunnableConfig): The configuration for the runnable.

    Returns:
        Command: A Command object containing the updates to the state after the review.
    """
    return await _harmonization_review_node_impl(state, config, concept="tissue", next_step="map_tissue_group_labels")


async def cell_type_harmonization_review_node(state: HarmonizationSubgraphState, config: RunnableConfig):
    """Pause for human review of the proposed cell type label harmonizations.

    Args:
        state (HarmonizationSubgraphState): The current state of the harmonization subgraph.
        config (RunnableConfig): The configuration for the runnable.

    Returns:
        Command: A Command object containing the updates to the state after the review.
    """
    return await _harmonization_review_node_impl(state, config, concept="cell_type", next_step="harmonize_sex_labels")


async def sex_harmonization_review_node(state: HarmonizationSubgraphState, config: RunnableConfig):
    """Pause for human review of the proposed sex label harmonizations.

    Args:
        state (HarmonizationSubgraphState): The current state of the harmonization subgraph.
        config (RunnableConfig): The configuration for the runnable.

    Returns:
        Command: A Command object containing the updates to the state after the review.
    """
    return await _harmonization_review_node_impl(state, config, concept="sex", next_step=None)


class _GroupReviewConceptConfig(TypedDict):
    """Typed shape for a group concept's human-review configuration."""

    review_step: str
    finalize_step: str
    title: str
    description: str
    interrupt_content: str
    item_field_name: str


_GROUP_REVIEW_CONCEPT_CONFIGS: dict[str, _GroupReviewConceptConfig] = {
    "disease_group": {
        "review_step": "review_disease_group_labels",
        "finalize_step": "group_disease_labels",
        "title": "Disease Group Label Harmonization Review",
        "description": (
            "Approve each proposed high-level disease grouping or override errors before "
            "they enter the curated dataset. Every row defaults to approved."
        ),
        "interrupt_content": (
            "I have proposed high-level disease groupings for the harmonized disease "
            "labels below. Please review each grouping before the finalized metadata "
            "table is written. You can approve every grouping as-is, or override any "
            "grouping with a corrected standardized term."
        ),
        "item_field_name": "harmonized disease labels",
    },
    "tissue_group": {
        "review_step": "review_tissue_group_labels",
        "finalize_step": "group_tissue_labels",
        "title": "Tissue Group Label Harmonization Review",
        "description": (
            "Approve each proposed high-level tissue grouping or override errors before "
            "they enter the curated dataset. Every row defaults to approved."
        ),
        "interrupt_content": (
            "I have proposed high-level tissue groupings for the harmonized tissue "
            "labels below. Please review each grouping before the finalized metadata "
            "table is written. You can approve every grouping as-is, or override any "
            "grouping with a corrected standardized term."
        ),
        "item_field_name": "harmonized tissue labels",
    },
}


async def _group_harmonization_review_node_impl(
    state: HarmonizationSubgraphState,
    config: RunnableConfig,
    *,
    group_concept: str,
) -> Command:
    """Pause for human review of a concept's proposed high-level group mappings.

    Loads the concept-level group mapping artifacts (guessed coarse labels, ontology
    selections, and candidates), builds one concept-level review card covering the union
    of harmonized terms across the datasets, and interrupts so the user can approve or
    override each proposed grouping. On resume, the submitted decisions are validated,
    applied via the harmonization tools, saved as a concept-level approved group artifact,
    and the workflow continues to the finalize step. Group reviews are not cached.

    Args:
        state: The current state of the harmonization subgraph.
        config: The configuration for the runnable.
        group_concept: The group concept being reviewed ("disease_group" or "tissue_group").

    Returns:
        A Command object containing the updates to the state after the review.
    """
    cfg = _GROUP_REVIEW_CONCEPT_CONFIGS[group_concept]
    review_step = cfg["review_step"]
    finalize_step = cfg["finalize_step"]
    accession_codes = get_accession_codes(state)
    if check_step_completion(review_step, state.datasets, accession_codes):
        return Command(
            update={
                "main_messages": [update_harmonization_progress_tracker(state)],
                "messages": [update_harmonization_progress_tracker(state)],
            }
        )
    running_accession_codes = sorted(
        [
            accession_code
            for accession_code in accession_codes
            if state.datasets[accession_code].steps[review_step].status in {"running", "not_started"}
        ]
    )
    return_dict = {
        "config": state.config.model_dump(),
        "datasets": {accession_code: state.datasets[accession_code].model_dump() for accession_code in running_accession_codes},
    }
    if not running_accession_codes:
        return_dict["messages"] = [update_harmonization_progress_tracker(state)]
        return_dict["main_messages"] = [update_harmonization_progress_tracker(state)]
        return Command(update=return_dict)
    # Only a genuinely missing artifact cancels the review; a present-but-
    # unloadable artifact indicates a data contract failure and must fail
    # loudly instead of silently skipping the human review.
    if _find_artifact_by_kind(None, f"{group_concept}_label_harmonization", state.config.artifacts) is None:
        for accession_code in running_accession_codes:
            return_dict["datasets"][accession_code]["steps"][review_step]["status"] = "canceled"
            return_dict["datasets"][accession_code]["steps"][finalize_step]["status"] = "canceled"
        return_dict["messages"] = [update_harmonization_progress_tracker(state)]
        return_dict["main_messages"] = [update_harmonization_progress_tracker(state)]
        return Command(update=return_dict)
    group_selection = _get_harmonization_results(group_concept, None, state.config.artifacts)
    group_guessed = None
    try:
        group_guessed = _get_guess_results(group_concept, None, state.config.artifacts)
    except ValueError:
        group_guessed = None
    group_candidates = _get_candidates_results(group_concept, None, state.config.artifacts)

    # The group mapping is computed once over the union of harmonized terms, so the
    # review is concept-level: the representative accession only keys the items.
    representative_accession = running_accession_codes[0]
    items = build_harmonization_review_items(
        accession_code=representative_accession,
        field_name=cfg["item_field_name"],
        selection=group_selection,
        guessed=group_guessed,
        candidates=group_candidates,
    )
    if not items:
        for accession_code in running_accession_codes:
            return_dict["datasets"][accession_code]["steps"][review_step]["status"] = "canceled"
            return_dict["datasets"][accession_code]["steps"][finalize_step]["status"] = "canceled"
        return_dict["messages"] = [update_harmonization_progress_tracker(state)]
        return_dict["main_messages"] = [update_harmonization_progress_tracker(state)]
        return Command(update=return_dict)

    review_id = _build_review_id(state, group_concept, running_accession_codes)
    payload = {
        "id": review_id,
        "title": cfg["title"],
        "description": cfg["description"],
        "items": [item.model_dump() for item in items],
        "actions": [{"id": "submit", "label": "Submit review"}],
    }
    tool_message = ToolMessage(
        id=review_id,
        content=cfg["interrupt_content"],
        tool_call_id=review_id,
        artifact=payload,
        additional_kwargs={
            "name": "harmonizationReview",
            "created_at": datetime.now(UTC).isoformat(),
        },
    )

    deps: Deps | None = config["configurable"].get("deps")  # type: ignore[assignment]
    if deps is not None and deps.provenance is not None:
        prov = deps.get_provenance(config["configurable"]["thread_id"])
        if prov is not None:
            for accession_code in running_accession_codes:
                prov.emit_harmonization_review_requested(
                    concept=group_concept,
                    accession_code=accession_code,
                    num_items=len(items),
                    step=review_step,
                )

    selection = interrupt(tool_message.model_dump())
    attempts = 0
    while True:
        try:
            submission_data = selection.get("data", {}) if isinstance(selection, dict) else {}
            submission = HarmonizationReviewSubmission.model_validate(submission_data)
            if not _submission_matches_items(submission, items):
                raise ValueError("submitted decisions do not match any pending review items")
            break
        except (ValidationError, ValueError):
            attempts += 1
            if attempts >= 3:
                raise
            selection = interrupt(tool_message.model_dump())

    approved = apply_harmonization_review_decisions(items, submission.decisions)
    return_dict["_current_step"] = review_step
    _save_approved_artifact(
        return_dict,
        None,
        approved,
        group_concept,
        state.config.output_root,
        config=config,
    )
    for accession_code in running_accession_codes:
        return_dict["datasets"][accession_code]["steps"][review_step]["status"] = "completed"
        return_dict["datasets"][accession_code]["steps"][finalize_step]["status"] = "running"
    if deps is not None and deps.provenance is not None:
        prov = deps.get_provenance(config["configurable"]["thread_id"])
        if prov is not None:
            for mapping in approved.mappings:
                prov.emit_harmonization_decision_applied(
                    concept=group_concept,
                    accession_code=None,
                    source_label=mapping.source_label,
                    decision=mapping.review_status,
                    final_term=mapping.standardized_term,
                    ontology_id=mapping.ontology_id,
                    step=review_step,
                )

    return_dict["messages"] = [update_harmonization_progress_tracker(state)]
    return_dict["main_messages"] = [update_harmonization_progress_tracker(state)]
    return Command(update=return_dict)


async def disease_group_harmonization_review_node(state: HarmonizationSubgraphState, config: RunnableConfig):
    """Pause for human review of the proposed disease group label harmonizations.

    Args:
        state (HarmonizationSubgraphState): The current state of the harmonization subgraph.
        config (RunnableConfig): The configuration for the runnable.

    Returns:
        Command: A Command object containing the updates to the state after the review.
    """
    return await _group_harmonization_review_node_impl(state, config, group_concept="disease_group")


async def tissue_group_harmonization_review_node(state: HarmonizationSubgraphState, config: RunnableConfig):
    """Pause for human review of the proposed tissue group label harmonizations.

    Args:
        state (HarmonizationSubgraphState): The current state of the harmonization subgraph.
        config (RunnableConfig): The configuration for the runnable.

    Returns:
        Command: A Command object containing the updates to the state after the review.
    """
    return await _group_harmonization_review_node_impl(state, config, group_concept="tissue_group")


async def harmonization_summary_node(state: HarmonizationSubgraphState, config: RunnableConfig):
    """
    Emits the end-of-run harmonization summary into the conversation.

    The summary reports, per concept, how many datasets were mapped, reviewed,
    and skipped, how many mappings were approved or overridden, and where the
    finalized metadata tables were written. The summary message has a
    deterministic id, so re-running a completed harmonization updates the same
    message instead of duplicating it.

    Args:
        state (HarmonizationSubgraphState): The current state of the harmonization subgraph.
        config (RunnableConfig): The configuration for the runnable.

    Returns:
        Command: A Command with the summary message appended to the conversation.
    """
    message = harmonization_summary_message(state)
    return Command(update={"messages": [message], "main_messages": [message]})
