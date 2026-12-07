import asyncio
import json
import os
from datetime import UTC, datetime

import pandas as pd
import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import END, START, StateGraph
from langgraph.types import Command
from methylcurate.agent.graphs.deps import Deps
from methylcurate.agent.llm.client import LLMConfig
from methylcurate.agent.nodes.harmonize import (
    _save_approved_artifact,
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
    ApprovedMapping,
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
    load_harmonization_decision_cache,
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
                PATOMapping(ontology="pato", source_label="M", target_label="Male"),
                PATOMapping(ontology="pato", source_label="F", target_label="Female"),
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
        assert items[0].standardized_term == "Male"
        assert items[0].interpreted_concept is None


class TestSexContract:
    def test_saved_sex_artifact_shape_loads_through_static_contract(self):
        """Regression test: the sex pipeline saves capitalized targets ('Male',
        'Female', 'Unknown/Other'); the static PATOMapping contract must accept
        exactly that vocabulary so the saved artifacts can be re-loaded."""
        payload = {
            "mappings": [
                {
                    "ontology": "pato",
                    "source_label": "Female",
                    "target_label": "Female",
                    "ontology_id": "PATO:0000383",
                    "notes": "Direct semantic match for female sex.",
                },
                {
                    "ontology": "pato",
                    "source_label": "Male",
                    "target_label": "Male",
                    "ontology_id": "PATO:0000384",
                    "notes": "Direct semantic match for male sex.",
                },
                {
                    "ontology": "pato",
                    "source_label": "unknown",
                    "target_label": "Unknown/Other",
                },
            ]
        }
        result = LabelMappingSet.model_validate(payload)
        assert all(isinstance(m, PATOMapping) for m in result.mappings)
        assert result.mappings[0].ontology_id == "PATO:0000383"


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


def _write_harmonization_artifacts(output_dir: str, accession_code: str = "GSE38608") -> list[ArtifactRef]:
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
                    "accession_code": accession_code,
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

    def test_wrong_card_submission_re_interrupts_then_completes(self, tmp_path):
        """A submission whose decisions match none of the pending items (e.g., a stale
        resubmission from a different card) re-presents the card instead of silently
        default-approving every item."""
        artifacts = _write_harmonization_artifacts(str(tmp_path / "GSE38608"))
        state = _make_review_state(str(tmp_path), artifacts)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "review-wrong-card-thread"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        payload = result["__interrupt__"][0].value["artifact"]

        wrong_submission = {
            "tool": {"name": "harmonizationReview", "tool_call_id": payload["id"]},
            "data": {
                "action": "submit",
                "decisions": [
                    {
                        "accession_code": "GSE38608",
                        "source_label": "label from a different review",
                        "decision": "approve",
                    }
                ],
            },
        }
        re_result = asyncio.run(graph.ainvoke(Command(resume=wrong_submission), cfg))
        assert "__interrupt__" in re_result
        re_payload = re_result["__interrupt__"][0].value["artifact"]
        assert re_payload["id"] == payload["id"]
        # No approved artifact was written by the wrong-card submission.
        assert not (tmp_path / "GSE38608" / "harmonization" / "approved_disease_labels.json").exists()

        correct_submission = {
            "tool": {"name": "harmonizationReview", "tool_call_id": payload["id"]},
            "data": {
                "action": "submit",
                "decisions": [
                    {
                        "accession_code": "GSE38608",
                        "source_label": "breast cancer (tumor)",
                        "decision": "approve",
                    },
                    {
                        "accession_code": "GSE38608",
                        "source_label": "weird value",
                        "decision": "approve",
                    },
                ],
            },
        }
        asyncio.run(graph.ainvoke(Command(resume=correct_submission), cfg))
        snapshot = graph.get_state(cfg)
        dataset_steps = snapshot.values["datasets"]["GSE38608"]["steps"]
        assert dataset_steps["review_disease_labels"]["status"] == "completed"
        assert (tmp_path / "GSE38608" / "harmonization" / "approved_disease_labels.json").exists()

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


MULTI_ACCESSIONS = ["GSE100001", "GSE100002", "GSE100003"]


def _write_sample_metadata(dataset_dir: str, accession_code: str) -> ArtifactRef:
    """Write a minimal dataset_metadata CSV artifact used for the decision cache key."""
    df = pd.DataFrame({"Disease_Status": ["breast cancer (tumor)", "weird value"]}, index=["S1", "S2"])
    path = os.path.join(dataset_dir, "sample_metadata.csv")
    df.to_csv(path)
    return ArtifactRef.model_validate({"accession_code": accession_code, "path": path, "kind": "dataset_metadata"})


class _NoCallLLM:
    """A fake LLM client used only for its config; fails loudly if invoked."""

    def __init__(self, config: LLMConfig):
        self.config = config

    async def acall_structured(self, *args, **kwargs):
        raise AssertionError("LLM was called during the review")


def _make_multi_accession_state(output_root: str, artifacts: list[ArtifactRef]) -> HarmonizationSubgraphState:
    datasets = {}
    for accession_code in MULTI_ACCESSIONS:
        dataset = HarmonizationDatasetState.model_validate({"accession": accession_code, "output_dir": os.path.join(output_root, accession_code)})
        dataset.steps["map_disease_labels_to_ontology"].status = "completed"
        dataset.steps["review_disease_labels"].status = "running"
        datasets[accession_code] = dataset
    return HarmonizationSubgraphState(
        run_id="multi-run",
        config=HarmonizationIngestionConfig(
            output_root=output_root,
            accessions=MULTI_ACCESSIONS,
            artifacts=[a.model_dump() for a in artifacts],
        ),
        messages=[
            HumanMessage(
                id="user-multi",
                content="harmonize datasets",
                additional_kwargs={"created_at": datetime.now(UTC).isoformat()},
            )
        ],
        datasets=datasets,
    )


class TestMultiAccessionReviewNode:
    def test_review_covers_all_accessions_and_saves_without_crashing(self, tmp_path):
        """Regression test: the per-accession artifact save loop must tolerate the
        ArtifactRef instances that consolidate_artifacts writes back into the
        return dict, which previously crashed on the second accession."""
        artifacts = []
        for accession_code in MULTI_ACCESSIONS:
            dataset_dir = tmp_path / accession_code
            dataset_dir.mkdir()
            artifacts.extend(_write_harmonization_artifacts(str(dataset_dir), accession_code=accession_code))
            artifacts.append(_write_sample_metadata(str(dataset_dir), accession_code))
        state = _make_multi_accession_state(str(tmp_path), artifacts)
        cache_root = str(tmp_path / "cache")
        deps = Deps(
            llm=_NoCallLLM(LLMConfig(provider="ollama", model="test-model")),
            provenance=None,
            token_tracker=None,
            cache_root=cache_root,
        )
        graph = _build_review_only_graph()
        cfg = {"configurable": {"deps": deps, "thread_id": "multi-review-thread"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        payload = result["__interrupt__"][0].value["artifact"]
        assert len(payload["items"]) == 3 * 2
        item_accessions = {item["accession_code"] for item in payload["items"]}
        assert item_accessions == set(MULTI_ACCESSIONS)

        decisions = []
        for accession_code in MULTI_ACCESSIONS:
            decisions.append(
                {
                    "accession_code": accession_code,
                    "source_label": "breast cancer (tumor)",
                    "decision": "approve",
                }
            )
            decisions.append(
                {
                    "accession_code": accession_code,
                    "source_label": "weird value",
                    "decision": "override" if accession_code == "GSE100002" else "approve",
                    "override_term": "unclassified disease",
                    **({"override_ontology_id": "MONDO:0021045"} if accession_code == "GSE100002" else {}),
                }
            )
        submission = {
            "tool": {"name": "harmonizationReview", "tool_call_id": payload["id"]},
            "data": {"action": "submit", "decisions": decisions},
        }
        asyncio.run(graph.ainvoke(Command(resume=submission), cfg))

        snapshot = graph.get_state(cfg)
        for accession_code in MULTI_ACCESSIONS:
            dataset_steps = snapshot.values["datasets"][accession_code]["steps"]
            assert dataset_steps["review_disease_labels"]["status"] == "completed"
            assert dataset_steps["map_disease_group_labels"]["status"] == "running"
            approved_path = tmp_path / accession_code / "harmonization" / "approved_disease_labels.json"
            assert approved_path.exists()
            with open(approved_path) as f:
                approved = json.load(f)
            by_source = {m["source_label"]: m for m in approved["mappings"]}
            assert by_source["breast cancer (tumor)"]["review_status"] == "approved"
            if accession_code == "GSE100002":
                assert by_source["weird value"]["review_status"] == "overridden"
                assert by_source["weird value"]["standardized_term"] == "unclassified disease"
            else:
                assert by_source["weird value"]["review_status"] == "approved"
            cache_entry = load_harmonization_decision_cache(
                cache_root,
                model="test-model",
                provider="ollama",
                accession_code=accession_code,
                concept="disease",
                field_name="disease_status",
                source_labels=["breast cancer (tumor)", "weird value"],
            )
            assert cache_entry is not None
            assert cache_entry.origin_run_id == "multi-run"


class TestSaveArtifactIdempotency:
    def _approved(self):
        return ApprovedLabelMappingSet(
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
                ),
            ]
        )

    def test_save_approved_artifact_tolerates_repeated_calls(self, tmp_path):
        """consolidate_artifacts writes ArtifactRef instances back into the return
        dict; a second save in the same invocation must not crash on them."""
        seed_path = tmp_path / "seed.json"
        seed_path.write_text("{}")
        return_dict = {
            "config": {
                "artifacts": [
                    {"accession_code": "GSE100001", "path": str(seed_path), "kind": "metadata_cache", "created_at": datetime.now(UTC).isoformat()}
                ]
            },
            "datasets": {},
        }
        first_dir = tmp_path / "GSE100001"
        second_dir = tmp_path / "GSE100002"
        first_dir.mkdir()
        second_dir.mkdir()

        _save_approved_artifact(return_dict, "GSE100001", self._approved(), "disease", str(first_dir))
        _save_approved_artifact(return_dict, "GSE100002", self._approved(), "disease", str(second_dir))

        kinds = [a["kind"] if isinstance(a, dict) else a.kind for a in return_dict["config"]["artifacts"]]
        assert kinds.count("disease_label_harmonization_approved") == 2
        assert "metadata_cache" in kinds


SEX_ACCESSIONS = ["GSE100001", "GSE100002"]


def _write_sex_review_artifacts(output_root: str) -> list[ArtifactRef]:
    """Write sex mapping/protocol/metadata artifacts for two accessions."""
    artifacts = []
    for accession_code in SEX_ACCESSIONS:
        dataset_dir = os.path.join(output_root, accession_code)
        harmonization_dir = os.path.join(dataset_dir, "harmonization")
        os.makedirs(harmonization_dir, exist_ok=True)
        sex_path = os.path.join(harmonization_dir, "harmonized_sex_labels.json")
        with open(sex_path, "w") as f:
            json.dump(
                {
                    "mappings": [
                        {
                            "ontology": "pato",
                            "source_label": "M",
                            "target_label": "Male",
                            "ontology_id": "PATO:0000384",
                            "notes": "Direct semantic match for male sex.",
                        },
                        {
                            "ontology": "pato",
                            "source_label": "F",
                            "target_label": "Female",
                            "ontology_id": "PATO:0000383",
                            "notes": "Direct semantic match for female sex.",
                        },
                    ]
                },
                f,
            )
        protocol_path = os.path.join(dataset_dir, "protocol.json")
        with open(protocol_path, "w") as f:
            json.dump({"sex": {"status": "present", "extraction": {"field_name": "sex"}}}, f)
        df = pd.DataFrame({"Sex": ["M", "F"]}, index=["S1", "S2"])
        metadata_path = os.path.join(dataset_dir, "sample_metadata.csv")
        df.to_csv(metadata_path)
        artifacts.extend(
            [
                ArtifactRef.model_validate({"accession_code": accession_code, "path": sex_path, "kind": "sex_label_harmonization"}),
                ArtifactRef.model_validate({"accession_code": accession_code, "path": protocol_path, "kind": "metadata_extraction_protocol"}),
                ArtifactRef.model_validate({"accession_code": accession_code, "path": metadata_path, "kind": "dataset_metadata"}),
            ]
        )
    return artifacts


def _make_sex_review_state(output_root: str, artifacts: list[ArtifactRef]) -> HarmonizationSubgraphState:
    datasets = {}
    for accession_code in SEX_ACCESSIONS:
        dataset = HarmonizationDatasetState.model_validate({"accession": accession_code, "output_dir": os.path.join(output_root, accession_code)})
        dataset.steps["harmonize_sex_labels"].status = "completed"
        dataset.steps["review_sex_labels"].status = "running"
        datasets[accession_code] = dataset
    return HarmonizationSubgraphState(
        run_id="sex-run",
        config=HarmonizationIngestionConfig(
            output_root=output_root,
            accessions=SEX_ACCESSIONS,
            artifacts=[a.model_dump() for a in artifacts],
        ),
        messages=[
            HumanMessage(
                id="user-sex",
                content="harmonize datasets",
                additional_kwargs={"created_at": datetime.now(UTC).isoformat()},
            )
        ],
        datasets=datasets,
    )


def _build_sex_review_only_graph():
    from methylcurate.agent.nodes.harmonize import sex_harmonization_review_node
    from methylcurate.utils.helper import check_step_completion, get_accession_codes

    g = StateGraph(HarmonizationSubgraphState)
    g.add_node("sex_harmonization_review_node", sex_harmonization_review_node)

    def route_after_review(state: HarmonizationSubgraphState) -> str:
        if check_step_completion("review_sex_labels", state.datasets, get_accession_codes(state)):
            return END
        return "sex_harmonization_review_node"

    g.add_edge(START, "sex_harmonization_review_node")
    g.add_conditional_edges(
        "sex_harmonization_review_node",
        route_after_review,
        {END: END, "sex_harmonization_review_node": "sex_harmonization_review_node"},
    )
    return g.compile(checkpointer=InMemorySaver())


class TestSexReviewNode:
    def test_sex_review_interrupts_and_resumes(self, tmp_path):
        """End-to-end regression: saved sex artifacts (capitalized 'Male'/'Female'
        targets) must load through the static contract and reach the review card."""
        from methylcurate.tools.harmonize import load_harmonization_decision_cache

        artifacts = _write_sex_review_artifacts(str(tmp_path))
        state = _make_sex_review_state(str(tmp_path), artifacts)
        cache_root = str(tmp_path / "cache")
        deps = Deps(
            llm=_NoCallLLM(LLMConfig(provider="ollama", model="test-model")),
            provenance=None,
            token_tracker=None,
            cache_root=cache_root,
        )
        graph = _build_sex_review_only_graph()
        cfg = {"configurable": {"deps": deps, "thread_id": "sex-review-thread"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        payload = result["__interrupt__"][0].value["artifact"]
        assert payload["title"] == "Sex Label Harmonization Review"
        assert len(payload["items"]) == 4  # 2 labels x 2 accessions
        by_accession = {}
        for item in payload["items"]:
            by_accession.setdefault(item["accession_code"], {})[item["source_label"]] = item
        for accession_code in SEX_ACCESSIONS:
            male = by_accession[accession_code]["M"]
            assert male["standardized_term"] == "Male"
            assert male["match_type"] == "ontology_match"
            assert male["ontology_id"] == "PATO:0000384"
            assert {c["label"] for c in male["candidates"]} == {"Male", "Female", "Unknown/Other"}

        decisions = []
        for accession_code in SEX_ACCESSIONS:
            decisions.append({"accession_code": accession_code, "source_label": "M", "decision": "approve"})
            decisions.append(
                {
                    "accession_code": accession_code,
                    "source_label": "F",
                    "decision": "override",
                    "override_term": "Female",
                    "notes": "Confirmed.",
                }
            )
        submission = {
            "tool": {"name": "harmonizationReview", "tool_call_id": payload["id"]},
            "data": {"action": "submit", "decisions": decisions},
        }
        asyncio.run(graph.ainvoke(Command(resume=submission), cfg))

        snapshot = graph.get_state(cfg)
        for accession_code in SEX_ACCESSIONS:
            dataset_steps = snapshot.values["datasets"][accession_code]["steps"]
            assert dataset_steps["review_sex_labels"]["status"] == "completed"
            approved_path = tmp_path / accession_code / "harmonization" / "approved_sex_labels.json"
            assert approved_path.exists()
            with open(approved_path) as f:
                approved = json.load(f)
            by_source = {m["source_label"]: m for m in approved["mappings"]}
            assert by_source["M"]["standardized_term"] == "Male"
            assert by_source["M"]["review_status"] == "approved"
            assert by_source["F"]["review_status"] == "overridden"
            cache_entry = load_harmonization_decision_cache(
                cache_root,
                model="test-model",
                provider="ollama",
                accession_code=accession_code,
                concept="sex",
                field_name="sex",
                source_labels=["F", "M"],
            )
            assert cache_entry is not None


class TestUnloadableArtifactFailsLoudly:
    def test_corrupt_harmonization_artifact_raises_instead_of_canceling(self, tmp_path):
        """A present-but-unloadable mapping artifact must propagate loudly instead
        of silently canceling the review (which previously hid contract bugs)."""
        from pydantic import ValidationError as PydanticValidationError

        dataset_dir = os.path.join(str(tmp_path), "GSE38608")
        harmonization_dir = os.path.join(dataset_dir, "harmonization")
        os.makedirs(harmonization_dir, exist_ok=True)
        broken_path = os.path.join(harmonization_dir, "harmonized_disease_labels.json")
        with open(broken_path, "w") as f:
            json.dump({"mappings": [{"ontology": "mondo"}]}, f)
        artifacts = [
            ArtifactRef.model_validate({"accession_code": "GSE38608", "path": broken_path, "kind": "disease_label_harmonization"}),
        ]
        dataset = HarmonizationDatasetState.model_validate({"accession": "GSE38608", "output_dir": dataset_dir})
        dataset.steps["map_disease_labels_to_ontology"].status = "completed"
        dataset.steps["review_disease_labels"].status = "running"
        state = HarmonizationSubgraphState(
            run_id="broken-run",
            config=HarmonizationIngestionConfig(output_root=str(tmp_path), accessions=["GSE38608"], artifacts=[a.model_dump() for a in artifacts]),
            messages=[
                HumanMessage(
                    id="user-broken",
                    content="harmonize GSE38608",
                    additional_kwargs={"created_at": datetime.now(UTC).isoformat()},
                )
            ],
            datasets={"GSE38608": dataset},
        )
        config = {"configurable": {"thread_id": "broken-artifact-thread"}}
        with pytest.raises(PydanticValidationError):
            asyncio.run(disease_harmonization_review_node(state, config))
