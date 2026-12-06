import asyncio
import json
import os
from datetime import UTC, datetime

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import END, START, StateGraph
from langgraph.types import Command
from methylcurate.agent.nodes.harmonize import (
    disease_harmonization_review_node,
)
from methylcurate.agent.state.models import (
    HarmonizationDatasetState,
    HarmonizationIngestionConfig,
    HarmonizationSubgraphState,
)
from methylcurate.contracts.common import ArtifactRef, StepStatus
from methylcurate.contracts.harmonize import (
    ApprovedLabelMappingSet,
    BestGuessMapping,
    HarmonizationReviewDecision,
    HarmonizationReviewItem,
    HarmonizationReviewSubmission,
    LabelMappingSet,
    MissingMapping,
    MondoMapping,
    PATOMapping,
)
from methylcurate.tools.harmonize import (
    apply_harmonization_review_decisions,
    build_harmonization_review_items,
    enrich_selection_with_ontology_ids,
)


def _mondo_selection():
    return LabelMappingSet(
        mappings=[
            MondoMapping(
                ontology="mondo",
                source_label="breast cancer",
                target_label="breast carcinoma",
                notes="Mapped to MONDO via OLS candidates.",
            ),
            BestGuessMapping(
                ontology="best_guess",
                source_label="weird value",
                target_label="weird value",
                notes="No ontology match found.",
            ),
        ]
    )


class TestEnrichSelectionWithOntologyIds:
    def test_attaches_ids_from_candidates(self):
        selection = _mondo_selection()
        candidates = {
            "breast cancer": [
                {"ontology": "mondo", "id": "MONDO:0007254", "label": "breast carcinoma"},
                {"ontology": "mondo", "id": "MONDO:0021522", "label": "intraductal breast carcinoma"},
            ]
        }
        result = enrich_selection_with_ontology_ids(selection, candidates)
        assert result.mappings[0].ontology_id == "MONDO:0007254"
        assert result.mappings[1].ontology_id is None

    def test_preserves_existing_id(self):
        selection = LabelMappingSet(
            mappings=[
                MondoMapping(
                    ontology="mondo",
                    source_label="breast cancer",
                    target_label="breast carcinoma",
                    ontology_id="MONDO:EXISTING",
                )
            ]
        )
        candidates = {"breast cancer": [{"ontology": "mondo", "id": "MONDO:0007254", "label": "breast carcinoma"}]}
        result = enrich_selection_with_ontology_ids(selection, candidates)
        assert result.mappings[0].ontology_id == "MONDO:EXISTING"


class TestBuildHarmonizationReviewItems:
    def test_builds_items_with_match_types_and_candidates(self):
        guessed = LabelMappingSet(
            mappings=[
                BestGuessMapping(
                    ontology="best_guess",
                    source_label="breast cancer (tumor)",
                    target_label="breast cancer",
                ),
                MissingMapping(ontology="missing", source_label="weird value"),
            ]
        )
        selection = _mondo_selection()
        candidates = {
            "breast cancer": [
                {"ontology": "mondo", "id": "MONDO:0007254", "label": "breast carcinoma"},
                {"ontology": "mondo", "id": "MONDO:0021522", "label": "intraductal breast carcinoma"},
            ]
        }
        items = build_harmonization_review_items(
            accession_code="GSE38608",
            field_name="disease status",
            selection=selection,
            guessed=guessed,
            candidates=candidates,
        )
        assert len(items) == 2
        first = items[0]
        assert first.source_label == "breast cancer (tumor)"
        assert first.interpreted_concept == "breast cancer"
        assert first.standardized_term == "breast carcinoma"
        assert first.match_type == "ontology_match"
        assert first.ontology == "mondo"
        assert len(first.candidates) == 2
        assert first.candidates[0].ontology_id == "MONDO:0007254"
        second = items[1]
        assert second.source_label == "weird value"
        assert second.interpreted_concept is None
        assert second.standardized_term == "weird value"
        assert second.match_type == "llm_fallback"
        assert second.ontology == "best_guess"

    def test_sex_path_without_guesses(self):
        selection = LabelMappingSet(
            mappings=[
                PATOMapping(ontology="pato", source_label="M", target_label="male"),
                PATOMapping(ontology="pato", source_label="F", target_label="female"),
            ]
        )
        items = build_harmonization_review_items(
            accession_code="GSE38608",
            field_name="sex",
            selection=selection,
            guessed=None,
            candidates=None,
        )
        assert len(items) == 2
        assert all(item.match_type == "ontology_match" for item in items)
        assert items[0].standardized_term == "male"
        assert items[0].interpreted_concept is None


class TestHarmonizationReviewDecisionContract:
    def test_override_requires_term(self):
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            HarmonizationReviewDecision(
                accession_code="GSE38608",
                source_label="cancer",
                decision="override",
                override_term="",
            )

    def test_override_with_term_validates(self):
        decision = HarmonizationReviewDecision(
            accession_code="GSE38608",
            source_label="cancer",
            decision="override",
            override_term="breast carcinoma",
        )
        assert decision.override_term == "breast carcinoma"

    def test_submission_round_trips(self):
        submission = HarmonizationReviewSubmission.model_validate(
            {
                "action": "submit",
                "decisions": [
                    {
                        "accession_code": "GSE38608",
                        "source_label": "cancer",
                        "decision": "approve",
                    }
                ],
            }
        )
        assert submission.decisions[0].decision == "approve"


class TestApplyHarmonizationReviewDecisions:
    def _items(self):
        return [
            HarmonizationReviewItem(
                accession_code="GSE38608",
                field_name="disease status",
                source_label="cancer",
                interpreted_concept="cancer",
                standardized_term="breast carcinoma",
                ontology_id="MONDO:0007254",
                ontology="mondo",
                match_type="ontology_match",
                reasoning="Mapped via OLS.",
                candidates=[
                    {"label": "breast carcinoma", "ontology_id": "MONDO:0007254"},
                    {"label": "intraductal breast carcinoma", "ontology_id": "MONDO:0021522"},
                ],
            ),
            HarmonizationReviewItem(
                accession_code="GSE38608",
                field_name="disease status",
                source_label="control",
                interpreted_concept=None,
                standardized_term="control",
                ontology_id=None,
                ontology="best_guess",
                match_type="llm_fallback",
                reasoning="No ontology match.",
                candidates=[],
            ),
        ]

    def test_approve_keeps_term(self):
        approved = apply_harmonization_review_decisions(
            self._items(),
            [
                HarmonizationReviewDecision(accession_code="GSE38608", source_label="cancer", decision="approve"),
                HarmonizationReviewDecision(accession_code="GSE38608", source_label="control", decision="approve"),
            ],
        )
        assert isinstance(approved, ApprovedLabelMappingSet)
        assert approved.mappings[0].review_status == "approved"
        assert approved.mappings[0].standardized_term == "breast carcinoma"
        assert approved.mappings[0].ontology_id == "MONDO:0007254"

    def test_override_applies_replacement_and_recovers_candidate_id(self):
        approved = apply_harmonization_review_decisions(
            self._items(),
            [
                HarmonizationReviewDecision(
                    accession_code="GSE38608",
                    source_label="cancer",
                    decision="override",
                    override_term="intraductal breast carcinoma",
                    notes="More specific term.",
                ),
            ],
        )
        assert approved.mappings[0].review_status == "overridden"
        assert approved.mappings[0].standardized_term == "intraductal breast carcinoma"
        assert approved.mappings[0].ontology_id == "MONDO:0021522"
        assert approved.mappings[0].reviewer_notes == "More specific term."
        assert approved.mappings[0].match_type == "ontology_match"

    def test_missing_decision_defaults_to_approve(self):
        approved = apply_harmonization_review_decisions(self._items(), [])
        assert all(m.review_status == "approved" for m in approved.mappings)
        assert approved.mappings[1].standardized_term == "control"


def _write_harmonization_artifacts(output_dir: str) -> list[ArtifactRef]:
    """Write disease guess/harmonization/candidates artifacts and return their ArtifactRefs."""
    harmonization_dir = os.path.join(output_dir, "harmonization")
    os.makedirs(harmonization_dir, exist_ok=True)
    guessed = LabelMappingSet(
        mappings=[
            BestGuessMapping(ontology="best_guess", source_label="breast cancer (tumor)", target_label="breast cancer"),
            MissingMapping(ontology="missing", source_label="weird value"),
        ]
    )
    harmonized = _mondo_selection()
    candidates = {
        "breast cancer": [
            {"ontology": "mondo", "id": "MONDO:0007254", "label": "breast carcinoma"},
        ]
    }
    paths = {
        f"{harmonization_dir}/guessed_disease_labels.json": guessed.model_dump(),
        f"{harmonization_dir}/harmonized_disease_labels.json": harmonized.model_dump(),
        f"{harmonization_dir}/disease_label_candidates.json": {"candidates": candidates},
    }
    artifacts = []
    for path, payload in paths.items():
        with open(path, "w") as f:
            json.dump(payload, f)
        kind = (
            "disease_label_guessing" if "guessed" in path else "disease_label_harmonization" if "harmonized" in path else "disease_label_candidates"
        )
        artifacts.append(
            ArtifactRef.model_validate(
                {
                    "accession_code": "GSE38608",
                    "path": path,
                    "kind": kind,
                    "created_at": datetime.now(UTC).isoformat(),
                }
            )
        )
    return artifacts


def _make_review_state(output_root: str, artifacts: list[ArtifactRef]) -> HarmonizationSubgraphState:
    dataset_dir = os.path.join(output_root, "GSE38608")
    dataset = HarmonizationDatasetState.model_validate({"accession": "GSE38608", "output_dir": dataset_dir})
    dataset.steps["map_disease_labels_to_ontology"].status = "completed"
    dataset.steps["review_disease_labels"].status = "running"
    return HarmonizationSubgraphState(
        run_id="test-run",
        config=HarmonizationIngestionConfig(
            output_root=output_root,
            accessions=["GSE38608"],
            artifacts=[a.model_dump() for a in artifacts],
        ),
        messages=[
            HumanMessage(
                id="user-1",
                content="harmonize GSE38608",
                additional_kwargs={"created_at": datetime.now(UTC).isoformat()},
            )
        ],
        datasets={"GSE38608": dataset},
    )


def _build_review_only_graph():
    g = StateGraph(HarmonizationSubgraphState)
    g.add_node("disease_harmonization_review_node", disease_harmonization_review_node)

    def route_after_review(state: HarmonizationSubgraphState) -> str:
        from methylcurate.utils.helper import check_step_completion, get_accession_codes

        if check_step_completion("review_disease_labels", state.datasets, get_accession_codes(state)):
            return END
        return "disease_harmonization_review_node"

    g.add_edge(START, "disease_harmonization_review_node")
    g.add_conditional_edges(
        "disease_harmonization_review_node",
        route_after_review,
        {END: END, "disease_harmonization_review_node": "disease_harmonization_review_node"},
    )
    return g.compile(checkpointer=InMemorySaver())


class TestHarmonizationReviewNode:
    def test_interrupts_with_review_payload_and_resumes(self, tmp_path):
        artifacts = _write_harmonization_artifacts(str(tmp_path / "GSE38608"))
        state = _make_review_state(str(tmp_path), artifacts)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "review-thread-1"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        interrupt_value = result["__interrupt__"][0].value
        assert interrupt_value["additional_kwargs"]["name"] == "harmonizationReview"
        payload = interrupt_value["artifact"]
        assert payload["title"] == "Disease Label Harmonization Review"
        assert len(payload["items"]) == 2
        assert payload["items"][0]["standardized_term"] == "breast carcinoma"
        assert payload["items"][0]["match_type"] == "ontology_match"
        assert payload["items"][1]["match_type"] == "llm_fallback"

        submission = {
            "tool": {"name": "harmonizationReview", "tool_call_id": payload["id"]},
            "data": {
                "action": "submit",
                "decisions": [
                    {
                        "accession_code": "GSE38608",
                        "source_label": "breast cancer (tumor)",
                        "decision": "override",
                        "override_term": "breast carcinoma",
                        "override_ontology_id": "MONDO:0007254",
                        "notes": "Confirmed.",
                    },
                    {
                        "accession_code": "GSE38608",
                        "source_label": "weird value",
                        "decision": "approve",
                    },
                ],
            },
        }
        asyncio.run(graph.ainvoke(Command(resume=submission), cfg))

        snapshot = graph.get_state(cfg)
        values = snapshot.values
        dataset_steps = values["datasets"]["GSE38608"]["steps"]
        assert dataset_steps["review_disease_labels"]["status"] == "completed"
        assert dataset_steps["map_disease_group_labels"]["status"] == "running"

        approved_path = os.path.join(str(tmp_path / "GSE38608"), "harmonization", "approved_disease_labels.json")
        assert os.path.exists(approved_path)
        with open(approved_path) as f:
            approved = json.load(f)
        assert approved["mappings"][0]["review_status"] == "overridden"
        assert approved["mappings"][0]["standardized_term"] == "breast carcinoma"
        assert approved["mappings"][1]["review_status"] == "approved"
        config_artifacts = values["config"]["artifacts"]
        kinds = {a["kind"] if isinstance(a, dict) else a.kind for a in config_artifacts}
        assert "disease_label_harmonization_approved" in kinds

    def test_invalid_resume_re_interrupts(self, tmp_path):
        artifacts = _write_harmonization_artifacts(str(tmp_path / "GSE38608"))
        state = _make_review_state(str(tmp_path), artifacts)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "review-thread-2"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result

        # A user typing free text instead of submitting decisions re-interrupts.
        re_result = asyncio.run(graph.ainvoke(Command(resume="just approve everything"), cfg))
        assert "__interrupt__" in re_result
        interrupt_value = re_result["__interrupt__"][0].value
        assert interrupt_value["additional_kwargs"]["name"] == "harmonizationReview"

    def test_review_cancels_when_mapping_artifacts_missing(self, tmp_path):
        dataset_dir = os.path.join(str(tmp_path), "GSE38608")
        os.makedirs(dataset_dir, exist_ok=True)
        dataset = HarmonizationDatasetState.model_validate({"accession": "GSE38608", "output_dir": dataset_dir})
        dataset.steps["map_disease_labels_to_ontology"].status = "completed"
        dataset.steps["review_disease_labels"].status = "running"
        state = HarmonizationSubgraphState(
            run_id="test-run",
            config=HarmonizationIngestionConfig(output_root=str(tmp_path), accessions=["GSE38608"]),
            messages=[
                HumanMessage(
                    id="user-2",
                    content="harmonize GSE38608",
                    additional_kwargs={"created_at": datetime.now(UTC).isoformat()},
                )
            ],
            datasets={"GSE38608": dataset},
        )
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "review-thread-3"}}
        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" not in result
        dataset_steps = result["datasets"]["GSE38608"]["steps"]
        assert dataset_steps["review_disease_labels"]["status"] == "canceled"
        assert dataset_steps["map_disease_group_labels"]["status"] == "canceled"


class TestReviewNodeStepDefaults:
    def test_default_steps_include_reviews(self):
        dataset = HarmonizationDatasetState(accession="GSE38608", output_dir="/tmp")
        for step in ("review_disease_labels", "review_tissue_labels", "review_cell_type_labels", "review_sex_labels"):
            assert step in dataset.steps

    def test_old_checkpoints_self_heal_missing_steps(self):
        legacy = {
            "accession": "GSE38608",
            "output_dir": "/tmp",
            "steps": {"map_disease_labels_to_ontology": {"status": "completed"}},
        }
        dataset = HarmonizationDatasetState.model_validate(legacy)
        assert dataset.steps["map_disease_labels_to_ontology"].status == "completed"
        assert "review_disease_labels" in dataset.steps


class TestReviewNodeExports:
    def test_all_review_nodes_exported(self):
        from methylcurate.agent.nodes import harmonize as mod

        for name in (
            "disease_harmonization_review_node",
            "tissue_harmonization_review_node",
            "cell_type_harmonization_review_node",
            "sex_harmonization_review_node",
        ):
            assert name in mod.__all__
            assert callable(getattr(mod, name))


class TestStepStatusPauseForReview:
    def test_step_status_supports_paused_for_review(self):
        step = StepStatus(status="paused_for_review")
        assert step.status == "paused_for_review"
