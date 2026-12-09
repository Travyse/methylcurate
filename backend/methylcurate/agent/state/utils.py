import json
import os
import uuid
from datetime import UTC, datetime
from typing import Any, get_args

from langchain_core.messages import HumanMessage, SystemMessage

from ...contracts.clocks import METHYLATION_CLOCK_NAMES
from ...contracts.geo import Concept as GEOConcepts
from ...contracts.geo import GEOMetadataExtractionResult
from ...contracts.qc import (
    CpGLevelQCInput,
    DNAmQCInput,
    InterarrayCorrelationQCInput,
    QcConfig,
    SampleLevelQCInput,
)
from ...utils.examples import (
    generate_general_geo_metadata_extraction_examples,
    generate_geo_metadata_extraction_examples,
    generate_router_clarification_examples,
    generate_router_interpretation_examples,
)
from ...utils.prompting import (
    generate_geo_system_concept_prompt,
    generate_geo_system_prompt,
    generate_router_system_prompt,
)
from .models import (
    BenchmarkingDatasetState,
    BenchmarkingIngestionConfig,
    BenchmarkingSubgraphState,
    DatasetQualityControlState,
    GeoDatasetState,
    GEOIngestionConfig,
    GeoIngestionSubgraphState,
    HarmonizationDatasetState,
    HarmonizationIngestionConfig,
    HarmonizationSubgraphState,
    HelpIngestionConfig,
    HelpSubgraphState,
    MainState,
    QualityControlIngestionConfig,
    QualityControlSubgraphState,
)


def _append_user_message(state: Any, user_text: str) -> None:
    if not user_text:
        return

    # attribute-style state
    if hasattr(state, "messages") and isinstance(state.messages, list):
        state.messages.append(
            HumanMessage(
                id=uuid.uuid4().hex,
                content=user_text,
                additional_kwargs={
                    "created_at": datetime.now(UTC).isoformat(),
                },
            )
        )
        return

    # dict-style state (MessagesState / TypedDict)
    if isinstance(state, dict):
        state.setdefault("messages", []).append(
            HumanMessage(
                id=uuid.uuid4().hex,
                content=user_text,
                additional_kwargs={
                    "created_at": datetime.now(UTC).isoformat(),
                },
            )
        )
        return

    # if neither works, fail loudly
    raise TypeError(f"State has no messages container: {type(state)}")


def _env_flag(name: str, default: bool = False) -> bool:
    """Read a boolean flag from the environment (unset means default)."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"true", "1", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    """Read an integer from the environment (unset or invalid means default)."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def make_geo_ingestion_state(run_id: str, params: dict[str, Any]) -> GeoIngestionSubgraphState:
    params["output_root"] = os.path.join(params.get("output_root", "outputs/"), "data")
    params.setdefault("rank_supplementary_files", _env_flag("MC_GEO_RANK_SUPPLEMENTARY_FILES", default=False))
    params.setdefault("supplementary_sniff_bytes", _env_int("MC_GEO_SUPPLEMENTARY_SNIFF_BYTES", default=65536))
    config = GEOIngestionConfig.model_validate(params)
    datasets = {}
    for accession_code in config.accessions:
        datasets[accession_code] = GeoDatasetState.model_validate(
            {"accession": accession_code, "output_dir": os.path.join(config.output_root, accession_code)}
        )

    general_system_present_examples = generate_general_geo_metadata_extraction_examples(is_missing=False)
    general_system_missing_examples = generate_general_geo_metadata_extraction_examples(is_missing=True)

    concept_examples = {
        concept: {
            "missing": generate_geo_metadata_extraction_examples(n_samples=10, concept=concept, is_missing=True),
            "present": generate_geo_metadata_extraction_examples(n_samples=10, concept=concept, is_missing=False),
        }
        for concept in get_args(GEOConcepts)
    }
    prompt_kwargs = {
        concept: {
            "concept": concept,
            "example_input_present": concept_examples[concept]["present"][0],
            "example_result_present": concept_examples[concept]["present"][1],
            "example_input_missing": concept_examples[concept]["missing"][0],
            "example_result_missing": concept_examples[concept]["missing"][1],
        }
        for concept in get_args(GEOConcepts)
    }
    general_kwargs = {
        "example_input_present": general_system_present_examples[0],
        "example_result_present": general_system_present_examples[1],
        "example_input_missing": general_system_missing_examples[0],
        "example_result_missing": general_system_missing_examples[1],
        "model_schema": json.dumps(GEOMetadataExtractionResult.model_json_schema(), indent=4),
    }

    return GeoIngestionSubgraphState(
        run_id=run_id,
        config=config,
        messages=[SystemMessage(content=generate_geo_system_prompt(**general_kwargs))],
        llm_messages=[SystemMessage(content=generate_geo_system_prompt(**general_kwargs))],
        concept_messages={
            concept: [SystemMessage(content=generate_geo_system_concept_prompt(**prompt_kwargs[concept]))] for concept in get_args(GEOConcepts)
        },
        datasets=datasets,
    )


def make_harmonization_state(run_id: str, params: dict[str, Any]) -> HarmonizationSubgraphState:
    params["output_root"] = os.path.join(params.get("output_root", "outputs/"), "data")
    config = HarmonizationIngestionConfig.model_validate(params)
    datasets = {}
    for accession_code in config.accessions:
        dataset_path = os.path.join(config.output_root, accession_code)
        os.makedirs(dataset_path, exist_ok=True)
        datasets[accession_code] = HarmonizationDatasetState.model_validate({"accession": accession_code, "output_dir": dataset_path})

    return HarmonizationSubgraphState(run_id=run_id, config=config, datasets=datasets)


def make_quality_control_state(run_id: str, params: dict[str, Any]) -> QualityControlSubgraphState:
    params["output_root"] = os.path.join(params.get("output_root", "outputs/"), "data")
    config = QualityControlIngestionConfig.model_validate(params)
    datasets = {}
    for accession_code in config.accessions:
        dataset_path = os.path.join(config.output_root, accession_code)
        os.makedirs(dataset_path, exist_ok=True)
        datasets[accession_code] = DatasetQualityControlState(
            accession=accession_code,
            output_dir=dataset_path,
        )

    state_kwargs: dict[str, Any] = {}

    config_path = os.getenv("QC_CONFIG_PATH")
    if config_path:
        qc_config = QcConfig.from_yaml(config_path)
        if qc_config is not None:
            if qc_config.dnam_cutoff is not None:
                state_kwargs["dnam_qc_input"] = DNAmQCInput(dnam_cutoff=qc_config.dnam_cutoff)
            if qc_config.sample_level_missing_cutoff is not None:
                state_kwargs["sample_level_qc_input"] = SampleLevelQCInput(missing_cutoff=qc_config.sample_level_missing_cutoff)
            if qc_config.cpg_level_missing_cutoff is not None:
                state_kwargs["cpg_level_qc_input"] = CpGLevelQCInput(missing_cutoff=qc_config.cpg_level_missing_cutoff)
            if qc_config.correlation_cutoff is not None:
                state_kwargs["interarray_correlation_qc_input"] = InterarrayCorrelationQCInput(correlation_cutoff=qc_config.correlation_cutoff)

    return QualityControlSubgraphState(run_id=run_id, config=config, datasets=datasets, **state_kwargs)


def make_benchmarking_state(run_id: str, params: dict[str, Any]) -> BenchmarkingSubgraphState:
    params["output_root"] = os.path.join(params.get("output_root", "outputs/"), "analysis")
    config = BenchmarkingIngestionConfig.model_validate(params)
    datasets = {}
    for accession_code in config.accessions:
        dataset_path = os.path.join(config.output_root, accession_code)
        os.makedirs(dataset_path, exist_ok=True)
        datasets[accession_code] = BenchmarkingDatasetState.model_validate({"accession": accession_code, "output_dir": dataset_path})

    return BenchmarkingSubgraphState(run_id=run_id, config=config, datasets=datasets)


def make_help_state(run_id: str, params: dict[str, Any]) -> HelpSubgraphState:
    config = HelpIngestionConfig.model_validate(params)
    return HelpSubgraphState(run_id=run_id, config=config)


# TODO: Later add visualizations


def make_subgraph_state(
    subgraph: str,
    run_id: str,
    params: dict[str, Any],
):
    if subgraph == "geo_retrieval":
        return make_geo_ingestion_state(run_id, params)
    elif subgraph == "harmonization":
        return make_harmonization_state(run_id, params)
    elif subgraph == "quality_control":
        return make_quality_control_state(run_id, params)
    elif subgraph == "benchmarking":
        return make_benchmarking_state(run_id, params)
    elif subgraph == "help":
        return make_help_state(run_id, params)
    else:
        raise ValueError(f"Unknown subgraph: {subgraph}")


def make_full_subgraph_state(
    subgraph: str,
    params: dict[str, Any],
):
    if subgraph == "geo_retrieval":
        return GeoIngestionSubgraphState.model_validate(params)
    elif subgraph == "harmonization":
        return HarmonizationSubgraphState.model_validate(params)
    elif subgraph == "quality_control":
        return QualityControlSubgraphState.model_validate(params)
    elif subgraph == "benchmarking":
        return BenchmarkingSubgraphState.model_validate(params)
    elif subgraph == "help":
        return HelpSubgraphState.model_validate(params)
    else:
        raise ValueError(f"Unknown subgraph: {subgraph}")


def _build_system_directories(output_root: str) -> None:
    os.makedirs(output_root, exist_ok=True)
    os.makedirs(os.path.join(output_root, "data"), exist_ok=True)
    os.makedirs(os.path.join(output_root, "data", "platforms"), exist_ok=True)
    os.makedirs(os.path.join(output_root, "analysis"), exist_ok=True)
    os.makedirs(os.path.join(output_root, "analysis", "plots"), exist_ok=True)
    os.makedirs(os.path.join(output_root, "logs"), exist_ok=True)


def make_main_state(
    *,
    run_id: str,
    default_output_root: str = "outputs/",
    user_request: str | None = None,
    next_action_hint: str | None = None,
) -> MainState:
    """
    Create an initial MainState for a new run.
    Keep fields explicit so checkpointing is deterministic.
    """
    output_dir = os.path.join(default_output_root, run_id)
    _build_system_directories(output_dir)
    example_input, example_output = generate_router_interpretation_examples(output_root=output_dir)
    (
        example_initial_user_query,
        example_initial_agent_response,
        example_follow_up_user_query,
        example_follow_up_agent_response,
    ) = generate_router_clarification_examples(output_root=output_dir)
    # Note: MainState expects NonEmptyStr for run_id; let Pydantic validate it.
    return MainState(
        run_id=run_id,
        default_output_root=output_dir,
        user_request=user_request or None,
        messages=[
            # SystemMessage(content=generate_system_prompt()),
            SystemMessage(
                content=generate_router_system_prompt(
                    root_dir=output_dir,
                    clock_catalog=json.dumps(list(METHYLATION_CLOCK_NAMES)),
                    example_input=example_input,
                    example_output=example_output.model_dump_json(indent=2),
                    example_initial_user_query=example_initial_user_query,
                    example_initial_agent_response=example_initial_agent_response.model_dump_json(indent=2),
                    example_follow_up_user_query=example_follow_up_user_query,
                    example_follow_up_agent_response=example_follow_up_agent_response.model_dump_json(indent=2),
                )
            )
        ],
        subgraphs={},  # no subgraphs started yet
        pending_reviews=None,  # empty list of pending review tickets
        artifacts=[],
        warnings=[],
        errors=[],
        datasets={},
        next_action_hint=next_action_hint or "Ready.",
    )


def get_dataset_for_subgraph(subgraph_name: str) -> Any:
    if subgraph_name == "geo_retrieval":
        return GeoDatasetState
    elif subgraph_name == "harmonization":
        return HarmonizationDatasetState
    elif subgraph_name == "quality_control":
        return DatasetQualityControlState
    elif subgraph_name == "help":
        return None
    else:
        raise ValueError(f"Unknown subgraph: {subgraph_name}")


# Register parameter schemas for each subgraph
from ..registry.nodes import PARAM_SCHEMAS  # noqa: E402

PARAM_SCHEMAS["geo_retrieval"] = GEOIngestionConfig
PARAM_SCHEMAS["harmonization"] = HarmonizationIngestionConfig
PARAM_SCHEMAS["quality_control"] = QualityControlIngestionConfig
PARAM_SCHEMAS["benchmarking"] = BenchmarkingIngestionConfig
PARAM_SCHEMAS["help"] = HelpIngestionConfig
