import asyncio
import json
import os
from datetime import UTC, datetime

import pandas as pd
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import END, START, StateGraph
from langgraph.types import Command
from methylcurate.agent.graphs.deps import Deps
from methylcurate.agent.graphs.harmonization import build_harmonization_graph
from methylcurate.agent.llm.client import LLMConfig
from methylcurate.agent.nodes.harmonize import (
    disease_group_harmonization_review_node,
    disease_group_mapping_node,
    higher_level_disease_mapping_node,
)
from methylcurate.agent.state.models import (
    HarmonizationDatasetState,
    HarmonizationIngestionConfig,
    HarmonizationSubgraphState,
)
from methylcurate.contracts.common import ArtifactRef
from methylcurate.contracts.harmonize import (
    ApprovedLabelMappingSet,
    ApprovedMapping,
    BestGuessMapping,
    LabelMappingSet,
    MondoMapping,
)

ACCESSION = "GSE38608"
GROUP_TERMS = ["breast carcinoma", "weird value"]


class _RaisingLLM:
    """A fake LLM client that fails loudly if a replay/cancel path ever calls it."""

    def __init__(self, config: LLMConfig):
        self.config = config

    async def acall_structured(self, *args, **kwargs):
        raise AssertionError("LLM was called")


def _fake_deps(cache_root: str | None = None) -> Deps:
    return Deps(
        llm=_RaisingLLM(LLMConfig(provider="ollama", model="test-model")),
        provenance=None,
        token_tracker=None,
        cache_root=cache_root,
    )


def _group_guessed() -> LabelMappingSet:
    return LabelMappingSet(
        mappings=[
            MondoMapping(ontology="mondo", source_label="breast carcinoma", target_label="cancer"),
            BestGuessMapping(ontology="best_guess", source_label="weird value", target_label="weird value"),
        ]
    )


def _group_selection() -> LabelMappingSet:
    return LabelMappingSet(
        mappings=[
            MondoMapping(ontology="mondo", source_label="cancer", target_label="cancer", ontology_id="MONDO:0045024"),
            BestGuessMapping(ontology="best_guess", source_label="weird value", target_label="Unknown/Other"),
        ]
    )


def _group_candidates() -> dict:
    return {
        "cancer": [{"ontology": "mondo", "id": "MONDO:0045024", "label": "cancer"}],
        "weird value": [],
    }


def _write_group_artifacts(output_root: str) -> list[ArtifactRef]:
    """Write the concept-level group mapping artifacts (accession_code=None)."""
    harmonization_dir = os.path.join(output_root, "harmonization")
    os.makedirs(harmonization_dir, exist_ok=True)
    guessed_path = os.path.join(harmonization_dir, "guessed_disease_group_labels.json")
    harmonized_path = os.path.join(harmonization_dir, "harmonized_disease_group_labels.json")
    candidates_path = os.path.join(harmonization_dir, "disease_group_label_candidates.json")
    with open(guessed_path, "w") as f:
        json.dump(_group_guessed().model_dump(), f)
    with open(harmonized_path, "w") as f:
        json.dump(_group_selection().model_dump(), f)
    with open(candidates_path, "w") as f:
        json.dump({"candidates": _group_candidates()}, f)
    return [
        ArtifactRef.model_validate({"path": guessed_path, "kind": "disease_group_label_guessing"}),
        ArtifactRef.model_validate({"path": harmonized_path, "kind": "disease_group_label_harmonization"}),
        ArtifactRef.model_validate({"path": candidates_path, "kind": "disease_group_label_candidates"}),
    ]


def _make_state(output_root: str, artifacts: list[ArtifactRef], *, running_step: str, next_step: str | None = None) -> HarmonizationSubgraphState:
    dataset_dir = os.path.join(output_root, ACCESSION)
    dataset = HarmonizationDatasetState.model_validate({"accession": ACCESSION, "output_dir": dataset_dir})
    dataset.steps[running_step].status = "running"
    if next_step is not None:
        dataset.steps[next_step].status = "not_started"
    return HarmonizationSubgraphState(
        run_id="test-run",
        config=HarmonizationIngestionConfig(
            output_root=output_root,
            accessions=[ACCESSION],
            artifacts=[a.model_dump() for a in artifacts],
        ),
        messages=[
            HumanMessage(
                id="user-1",
                content="harmonize GSE38608",
                additional_kwargs={"created_at": datetime.now(UTC).isoformat()},
            )
        ],
        datasets={ACCESSION: dataset},
    )


def _build_group_review_only_graph():
    from methylcurate.utils.helper import check_step_completion, get_accession_codes

    g = StateGraph(HarmonizationSubgraphState)
    g.add_node("disease_group_harmonization_review_node", disease_group_harmonization_review_node)

    def route_after_review(state: HarmonizationSubgraphState) -> str:
        if check_step_completion("review_disease_group_labels", state.datasets, get_accession_codes(state)):
            return END
        return "disease_group_harmonization_review_node"

    g.add_edge(START, "disease_group_harmonization_review_node")
    g.add_conditional_edges(
        "disease_group_harmonization_review_node",
        route_after_review,
        {END: END, "disease_group_harmonization_review_node": "disease_group_harmonization_review_node"},
    )
    return g.compile(checkpointer=InMemorySaver())


class TestGroupReviewNode:
    def test_interrupts_with_group_payload_and_resumes(self, tmp_path):
        artifacts = _write_group_artifacts(str(tmp_path))
        cache_root = str(tmp_path / "cache")
        state = _make_state(str(tmp_path), artifacts, running_step="review_disease_group_labels")
        graph = _build_group_review_only_graph()
        cfg = {"configurable": {"deps": _fake_deps(cache_root), "thread_id": "group-review-thread"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        interrupt_value = result["__interrupt__"][0].value
        assert interrupt_value["additional_kwargs"]["name"] == "harmonizationReview"
        payload = interrupt_value["artifact"]
        assert payload["title"] == "Disease Group Label Harmonization Review"
        assert "decisions" not in payload
        assert len(payload["items"]) == 2
        by_source = {item["source_label"]: item for item in payload["items"]}
        assert by_source["breast carcinoma"]["standardized_term"] == "cancer"
        assert by_source["breast carcinoma"]["match_type"] == "ontology_match"
        assert by_source["breast carcinoma"]["ontology_id"] == "MONDO:0045024"
        assert by_source["weird value"]["match_type"] == "llm_fallback"

        submission = {
            "tool": {"name": "harmonizationReview", "tool_call_id": payload["id"]},
            "data": {
                "action": "submit",
                "decisions": [
                    {
                        "accession_code": ACCESSION,
                        "source_label": "breast carcinoma",
                        "decision": "override",
                        "override_term": "neoplasm",
                        "override_ontology_id": "MONDO:0008220",
                        "notes": "Broader grouping.",
                    },
                    {
                        "accession_code": ACCESSION,
                        "source_label": "weird value",
                        "decision": "approve",
                    },
                ],
            },
        }
        asyncio.run(graph.ainvoke(Command(resume=submission), cfg))

        snapshot = graph.get_state(cfg)
        dataset_steps = snapshot.values["datasets"][ACCESSION]["steps"]
        assert dataset_steps["review_disease_group_labels"]["status"] == "completed"
        assert dataset_steps["group_disease_labels"]["status"] == "running"

        approved_group_path = tmp_path / "harmonization" / "approved_disease_group_labels.json"
        assert approved_group_path.exists()
        with open(approved_group_path) as f:
            approved_group = json.load(f)
        by_source = {m["source_label"]: m for m in approved_group["mappings"]}
        assert by_source["breast carcinoma"]["review_status"] == "overridden"
        assert by_source["breast carcinoma"]["standardized_term"] == "neoplasm"
        assert by_source["weird value"]["review_status"] == "approved"

        # Group reviews are not cached: no cache entries are written.
        assert not os.path.exists(cache_root)

    def test_group_review_cancels_when_group_artifacts_missing(self, tmp_path):
        state = _make_state(str(tmp_path), [], running_step="review_disease_group_labels")
        graph = _build_group_review_only_graph()
        cfg = {"configurable": {"deps": _fake_deps(), "thread_id": "group-review-cancel-thread"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" not in result
        dataset_steps = result["datasets"][ACCESSION]["steps"]
        assert dataset_steps["review_disease_group_labels"]["status"] == "canceled"
        assert dataset_steps["group_disease_labels"]["status"] == "canceled"

    def test_wrong_card_submission_re_interrupts_then_completes(self, tmp_path):
        """A stale resubmission of granular-review decisions must not silently
        default-approve the group mappings; the group card is re-presented."""
        artifacts = _write_group_artifacts(str(tmp_path))
        state = _make_state(str(tmp_path), artifacts, running_step="review_disease_group_labels")
        graph = _build_group_review_only_graph()
        cfg = {"configurable": {"deps": _fake_deps(), "thread_id": "group-wrong-card-thread"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        payload = result["__interrupt__"][0].value["artifact"]

        # Granular-review style decisions: source labels do not match group terms.
        stale_submission = {
            "tool": {"name": "harmonizationReview", "tool_call_id": payload["id"]},
            "data": {
                "action": "submit",
                "decisions": [
                    {
                        "accession_code": ACCESSION,
                        "source_label": "breast cancer (tumor)",
                        "decision": "approve",
                    }
                ],
            },
        }
        re_result = asyncio.run(graph.ainvoke(Command(resume=stale_submission), cfg))
        assert "__interrupt__" in re_result
        re_payload = re_result["__interrupt__"][0].value["artifact"]
        assert re_payload["id"] == payload["id"]
        assert not (tmp_path / "harmonization" / "approved_disease_group_labels.json").exists()

        correct_submission = {
            "tool": {"name": "harmonizationReview", "tool_call_id": payload["id"]},
            "data": {
                "action": "submit",
                "decisions": [
                    {
                        "accession_code": ACCESSION,
                        "source_label": "breast carcinoma",
                        "decision": "approve",
                    },
                    {
                        "accession_code": ACCESSION,
                        "source_label": "weird value",
                        "decision": "approve",
                    },
                ],
            },
        }
        asyncio.run(graph.ainvoke(Command(resume=correct_submission), cfg))
        snapshot = graph.get_state(cfg)
        dataset_steps = snapshot.values["datasets"][ACCESSION]["steps"]
        assert dataset_steps["review_disease_group_labels"]["status"] == "completed"
        assert dataset_steps["group_disease_labels"]["status"] == "running"
        assert (tmp_path / "harmonization" / "approved_disease_group_labels.json").exists()


def _write_approved_artifacts(output_root: str) -> list[ArtifactRef]:
    """Write per-accession approved granular + concept-level approved group artifacts."""
    artifacts = _write_group_artifacts(output_root)
    harmonization_dir = os.path.join(output_root, "harmonization")
    approved_group_path = os.path.join(harmonization_dir, "approved_disease_group_labels.json")
    approved_group = ApprovedLabelMappingSet(
        mappings=[
            ApprovedMapping(
                source_label="breast carcinoma",
                interpreted_concept="cancer",
                standardized_term="neoplasm",
                ontology_id="MONDO:0008220",
                ontology="mondo",
                match_type="ontology_match",
                reasoning="Grouped to a broader category.",
                review_status="overridden",
                reviewer_notes="Broader grouping.",
            ),
            ApprovedMapping(
                source_label="weird value",
                interpreted_concept=None,
                standardized_term="Unknown/Other",
                ontology_id=None,
                ontology="best_guess",
                match_type="llm_fallback",
                reasoning=None,
                review_status="approved",
                reviewer_notes=None,
            ),
        ]
    )
    with open(approved_group_path, "w") as f:
        json.dump(approved_group.model_dump(), f)

    dataset_dir = os.path.join(output_root, ACCESSION)
    os.makedirs(dataset_dir, exist_ok=True)
    approved_granular_path = os.path.join(dataset_dir, "approved_disease_labels.json")
    approved_granular = ApprovedLabelMappingSet(
        mappings=[
            ApprovedMapping(
                source_label="breast cancer (tumor)",
                interpreted_concept="breast cancer",
                standardized_term="breast carcinoma",
                ontology_id="MONDO:0007254",
                ontology="mondo",
                match_type="ontology_match",
                reasoning="Mapped via OLS.",
                review_status="approved",
                reviewer_notes=None,
            ),
            ApprovedMapping(
                source_label="weird value",
                interpreted_concept=None,
                standardized_term="weird value",
                ontology_id=None,
                ontology="best_guess",
                match_type="llm_fallback",
                reasoning=None,
                review_status="approved",
                reviewer_notes=None,
            ),
        ]
    )
    with open(approved_granular_path, "w") as f:
        json.dump(approved_granular.model_dump(), f)
    return artifacts + [
        ArtifactRef.model_validate({"path": approved_group_path, "kind": "disease_group_label_harmonization_approved"}),
        ArtifactRef.model_validate({"accession_code": ACCESSION, "path": approved_granular_path, "kind": "disease_label_harmonization_approved"}),
    ]


class TestFinalizeNode:
    def test_writes_csv_with_group_provenance_columns(self, tmp_path):
        artifacts = _write_approved_artifacts(str(tmp_path))
        state = _make_state(str(tmp_path), artifacts, running_step="group_disease_labels")
        config = {"configurable": {"deps": _fake_deps(), "thread_id": "finalize-thread"}}

        command = asyncio.run(higher_level_disease_mapping_node(state, config))
        dataset_steps = command.update["datasets"][ACCESSION]["steps"]
        assert dataset_steps["group_disease_labels"]["status"] == "completed"
        assert dataset_steps["map_tissue_labels_to_ontology"]["status"] == "running"

        csv_path = tmp_path / ACCESSION / "disease_harmonization_metadata.csv"
        assert csv_path.exists()
        df = pd.read_csv(csv_path, index_col=0)
        expected_columns = [
            "original_label",
            "harmonized_label",
            "harmonized_group_label",
            "ontology_id",
            "match_type",
            "review_status",
            "reviewer_notes",
            "group_ontology_id",
            "group_match_type",
            "group_review_status",
            "group_reviewer_notes",
        ]
        assert list(df.columns) == expected_columns
        by_original = {row["original_label"]: row for _, row in df.iterrows()}
        granular = by_original["breast cancer (tumor)"]
        assert granular["harmonized_label"] == "breast carcinoma"
        assert granular["harmonized_group_label"] == "neoplasm"
        assert granular["group_ontology_id"] == "MONDO:0008220"
        assert granular["group_review_status"] == "overridden"
        assert granular["group_reviewer_notes"] == "Broader grouping."
        assert granular["ontology_id"] == "MONDO:0007254"
        assert granular["review_status"] == "approved"
        fallback = by_original["weird value"]
        assert fallback["harmonized_group_label"] == "Unknown/Other"
        assert fallback["group_review_status"] == "approved"

    def test_cancels_when_approved_group_missing(self, tmp_path):
        harmonization_dir = os.path.join(str(tmp_path), "harmonization")
        os.makedirs(harmonization_dir, exist_ok=True)
        dataset_dir = os.path.join(str(tmp_path), ACCESSION)
        os.makedirs(dataset_dir, exist_ok=True)
        approved_granular_path = os.path.join(dataset_dir, "approved_disease_labels.json")
        approved_granular = ApprovedLabelMappingSet(
            mappings=[
                ApprovedMapping(
                    source_label="breast cancer (tumor)",
                    interpreted_concept=None,
                    standardized_term="breast carcinoma",
                    ontology_id=None,
                    ontology="mondo",
                    match_type="ontology_match",
                    review_status="approved",
                ),
            ]
        )
        with open(approved_granular_path, "w") as f:
            json.dump(approved_granular.model_dump(), f)
        artifacts = [
            ArtifactRef.model_validate({"accession_code": ACCESSION, "path": approved_granular_path, "kind": "disease_label_harmonization_approved"}),
        ]
        state = _make_state(str(tmp_path), artifacts, running_step="group_disease_labels")
        config = {"configurable": {"deps": _fake_deps(), "thread_id": "finalize-cancel-thread"}}

        command = asyncio.run(higher_level_disease_mapping_node(state, config))
        dataset_steps = command.update["datasets"][ACCESSION]["steps"]
        assert dataset_steps["group_disease_labels"]["status"] == "canceled"
        assert not (tmp_path / ACCESSION / "disease_harmonization_metadata.csv").exists()


class TestGroupMappingNode:
    def test_cancels_without_approved_granular(self, tmp_path):
        state = _make_state(str(tmp_path), [], running_step="map_disease_group_labels")
        config = {"configurable": {"deps": _fake_deps(), "thread_id": "group-mapping-thread"}}

        command = asyncio.run(disease_group_mapping_node(state, config))
        dataset_steps = command.update["datasets"][ACCESSION]["steps"]
        assert dataset_steps["map_disease_group_labels"]["status"] == "canceled"
        assert dataset_steps["review_disease_group_labels"]["status"] == "canceled"
        assert dataset_steps["group_disease_labels"]["status"] == "canceled"


class TestGraphStructure:
    def test_graph_contains_group_nodes(self):
        g = build_harmonization_graph()
        expected_nodes = {
            "disease_group_mapping_node",
            "disease_group_harmonization_review_node",
            "tissue_group_mapping_node",
            "tissue_group_harmonization_review_node",
            "harmonization_summary_node",
        }
        assert expected_nodes.issubset(set(g.nodes.keys()))
        assert len(g.nodes) == 15

    def test_default_steps_include_group_steps(self):
        dataset = HarmonizationDatasetState(accession=ACCESSION, output_dir="/tmp")
        for step in ("map_disease_group_labels", "review_disease_group_labels", "map_tissue_group_labels", "review_tissue_group_labels"):
            assert step in dataset.steps

    def test_old_checkpoints_self_heal_missing_group_steps(self):
        legacy = {
            "accession": ACCESSION,
            "output_dir": "/tmp",
            "steps": {"map_disease_labels_to_ontology": {"status": "completed"}},
        }
        dataset = HarmonizationDatasetState.model_validate(legacy)
        assert "map_disease_group_labels" in dataset.steps
        assert "review_tissue_group_labels" in dataset.steps
