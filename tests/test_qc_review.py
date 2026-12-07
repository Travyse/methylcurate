import asyncio
import json
import os

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import END, START, StateGraph
from langgraph.types import Command
from methylcurate.agent.nodes.qc import quality_control_review_node
from methylcurate.agent.state.models import (
    DatasetQualityControlState,
    QualityControlIngestionConfig,
    QualityControlSubgraphState,
)
from methylcurate.contracts.qc import (
    DNAmQCInput,
    QCReviewField,
    QCReviewSubmission,
    SampleLevelQCInput,
    build_qc_review_fields,
)
from methylcurate.utils.helper import check_step_completion, get_accession_codes
from pydantic import ValidationError


def _valid_submission_data():
    return {
        "action": "submit",
        "values": [
            {"key": "dnam_cutoff", "value": 0.95},
            {"key": "sample_level_missing_cutoff", "value": 0.05},
            {"key": "cpg_level_missing_cutoff", "value": 0.15},
            {"key": "correlation_cutoff", "value": 0.85},
        ],
    }


class TestQCReviewContract:
    def test_valid_submission_round_trips(self):
        submission = QCReviewSubmission.model_validate(_valid_submission_data())
        assert submission.action == "submit"
        values_by_key = {value.key: value.value for value in submission.values}
        assert values_by_key["dnam_cutoff"] == 0.95
        assert values_by_key["correlation_cutoff"] == 0.85

    def test_out_of_range_value_rejected(self):
        data = _valid_submission_data()
        data["values"][0]["value"] = 1.5
        with pytest.raises(ValidationError):
            QCReviewSubmission.model_validate(data)

    def test_negative_value_rejected(self):
        data = _valid_submission_data()
        data["values"][1]["value"] = -0.1
        with pytest.raises(ValidationError):
            QCReviewSubmission.model_validate(data)

    def test_missing_key_rejected(self):
        data = _valid_submission_data()
        del data["values"][2]
        with pytest.raises(ValidationError):
            QCReviewSubmission.model_validate(data)

    def test_duplicate_key_rejected(self):
        data = _valid_submission_data()
        data["values"][1]["key"] = "dnam_cutoff"
        with pytest.raises(ValidationError):
            QCReviewSubmission.model_validate(data)

    def test_unknown_key_rejected(self):
        data = _valid_submission_data()
        data["values"][0]["key"] = "not_a_qc_parameter"
        with pytest.raises(ValidationError):
            QCReviewSubmission.model_validate(data)

    def test_non_numeric_value_rejected(self):
        data = _valid_submission_data()
        data["values"][0]["value"] = "not-a-number"
        with pytest.raises(ValidationError):
            QCReviewSubmission.model_validate(data)

    def test_build_qc_review_fields_uses_given_defaults(self):
        fields = build_qc_review_fields(
            dnam_cutoff=0.9,
            sample_level_missing_cutoff=0.2,
            cpg_level_missing_cutoff=0.25,
            correlation_cutoff=0.8,
        )
        assert [field.key for field in fields] == [
            "dnam_cutoff",
            "sample_level_missing_cutoff",
            "cpg_level_missing_cutoff",
            "correlation_cutoff",
        ]
        values = {field.key: field.value for field in fields}
        assert values == {
            "dnam_cutoff": 0.9,
            "sample_level_missing_cutoff": 0.2,
            "cpg_level_missing_cutoff": 0.25,
            "correlation_cutoff": 0.8,
        }
        for field in fields:
            assert field.min == 0.0
            assert field.max == 1.0

    def test_field_default_out_of_bounds_rejected(self):
        with pytest.raises(ValidationError):
            QCReviewField(
                key="dnam_cutoff",
                label="Minimum DNAm value",
                description="test",
                value=1.2,
                min=0.0,
                max=1.0,
            )

    def test_submission_model_dump_round_trips(self):
        submission = QCReviewSubmission.model_validate(_valid_submission_data())
        restored = QCReviewSubmission.model_validate(submission.model_dump())
        assert [v.key for v in restored.values] == [v.key for v in submission.values]


def _make_qc_state(tmp_path, *, accessions=None, with_config_inputs=False):
    accessions = accessions or ["GSE12345"]
    dataset_path = os.path.join(str(tmp_path), accessions[0])
    os.makedirs(dataset_path, exist_ok=True)
    datasets = {
        accession: DatasetQualityControlState(accession=accession, output_dir=os.path.join(str(tmp_path), accession)) for accession in accessions
    }
    state_kwargs = {}
    if with_config_inputs:
        state_kwargs = {
            "dnam_qc_input": DNAmQCInput(dnam_cutoff=0.9),
            "sample_level_qc_input": SampleLevelQCInput(missing_cutoff=0.2),
        }
    return QualityControlSubgraphState(
        run_id="test-run",
        config=QualityControlIngestionConfig(output_root=str(tmp_path), accessions=accessions),
        messages=[
            HumanMessage(
                id="user-qc-1",
                content=f"run quality control on {', '.join(accessions)}",
            )
        ],
        datasets=datasets,
        **state_kwargs,
    )


def _build_review_only_graph():
    g = StateGraph(QualityControlSubgraphState)
    g.add_node("quality_control_review_node", quality_control_review_node)

    def route_after_review(state: QualityControlSubgraphState) -> str:
        if check_step_completion("review_quality_control", state.datasets, get_accession_codes(state)):
            return END
        return "quality_control_review_node"

    g.add_edge(START, "quality_control_review_node")
    g.add_conditional_edges(
        "quality_control_review_node",
        route_after_review,
        {END: END, "quality_control_review_node": "quality_control_review_node"},
    )
    return g.compile(checkpointer=InMemorySaver())


class TestQCReviewNode:
    def test_interrupts_with_review_payload_and_resumes(self, tmp_path):
        state = _make_qc_state(tmp_path)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "qc-review-thread-1"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        interrupt_value = result["__interrupt__"][0].value
        assert interrupt_value["additional_kwargs"]["name"] == "qcReview"
        payload = interrupt_value["artifact"]
        assert payload["title"] == "Quality Control Parameter Review"
        assert payload["actions"] == [{"id": "submit", "label": "Submit QC parameters"}]
        assert [field["key"] for field in payload["fields"]] == [
            "dnam_cutoff",
            "sample_level_missing_cutoff",
            "cpg_level_missing_cutoff",
            "correlation_cutoff",
        ]
        defaults = {field["key"]: field["value"] for field in payload["fields"]}
        assert defaults == {
            "dnam_cutoff": 0.96,
            "sample_level_missing_cutoff": 0.1,
            "cpg_level_missing_cutoff": 0.2,
            "correlation_cutoff": 0.9,
        }
        for field in payload["fields"]:
            assert field["min"] == 0.0
            assert field["max"] == 1.0

        submission = {
            "tool": {"name": "qcReview", "tool_call_id": payload["id"]},
            "data": _valid_submission_data(),
        }
        asyncio.run(graph.ainvoke(Command(resume=submission), cfg))

        snapshot = graph.get_state(cfg)
        values = snapshot.values
        dataset_steps = values["datasets"]["GSE12345"]["steps"]
        assert dataset_steps["review_quality_control"]["status"] == "completed"
        assert dataset_steps["quality_control"]["status"] == "running"

        def _field_value(input_obj, field):
            return input_obj[field] if isinstance(input_obj, dict) else getattr(input_obj, field)

        assert _field_value(values["dnam_qc_input"], "dnam_cutoff") == 0.95
        assert _field_value(values["sample_level_qc_input"], "missing_cutoff") == 0.05
        assert _field_value(values["cpg_level_qc_input"], "missing_cutoff") == 0.15
        assert _field_value(values["interarray_correlation_qc_input"], "correlation_cutoff") == 0.85

    def test_config_defaults_prefill_card(self, tmp_path):
        state = _make_qc_state(tmp_path, with_config_inputs=True)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "qc-review-thread-2"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        payload = result["__interrupt__"][0].value["artifact"]
        values = {field["key"]: field["value"] for field in payload["fields"]}
        assert values["dnam_cutoff"] == 0.9
        assert values["sample_level_missing_cutoff"] == 0.2
        # Fields without configured inputs fall back to built-in defaults.
        assert values["cpg_level_missing_cutoff"] == 0.2
        assert values["correlation_cutoff"] == 0.9

    def test_invalid_resume_re_interrupts_then_completes(self, tmp_path):
        state = _make_qc_state(tmp_path)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "qc-review-thread-3"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        payload = result["__interrupt__"][0].value["artifact"]

        # Free text re-interrupts.
        re_result = asyncio.run(graph.ainvoke(Command(resume="just use defaults"), cfg))
        assert "__interrupt__" in re_result
        assert re_result["__interrupt__"][0].value["additional_kwargs"]["name"] == "qcReview"

        # Out-of-range values re-interrupt.
        bad_submission = {
            "tool": {"name": "qcReview", "tool_call_id": payload["id"]},
            "data": {
                "action": "submit",
                "values": [
                    {"key": "dnam_cutoff", "value": 2.0},
                    {"key": "sample_level_missing_cutoff", "value": 0.1},
                    {"key": "cpg_level_missing_cutoff", "value": 0.2},
                    {"key": "correlation_cutoff", "value": 0.9},
                ],
            },
        }
        re_result = asyncio.run(graph.ainvoke(Command(resume=bad_submission), cfg))
        assert "__interrupt__" in re_result
        re_payload = re_result["__interrupt__"][0].value["artifact"]
        assert re_payload["id"] == payload["id"]

        # A valid submission then completes the review.
        good_submission = {
            "tool": {"name": "qcReview", "tool_call_id": payload["id"]},
            "data": _valid_submission_data(),
        }
        asyncio.run(graph.ainvoke(Command(resume=good_submission), cfg))
        snapshot = graph.get_state(cfg)
        dataset_steps = snapshot.values["datasets"]["GSE12345"]["steps"]
        assert dataset_steps["review_quality_control"]["status"] == "completed"

    def test_three_invalid_submissions_raise(self, tmp_path):
        state = _make_qc_state(tmp_path)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "qc-review-thread-4"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result

        asyncio.run(graph.ainvoke(Command(resume="nope"), cfg))
        asyncio.run(graph.ainvoke(Command(resume="still nope"), cfg))
        with pytest.raises(ValidationError):
            asyncio.run(graph.ainvoke(Command(resume="third strike"), cfg))

    def test_skips_interrupt_when_review_already_completed(self, tmp_path):
        state = _make_qc_state(tmp_path)
        for dataset in state.datasets.values():
            dataset.steps["review_quality_control"].status = "completed"
            dataset.steps["quality_control"].status = "completed"
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "qc-review-thread-5"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" not in result

    def test_review_covers_multiple_accessions(self, tmp_path):
        state = _make_qc_state(tmp_path, accessions=["GSE11111", "GSE22222"])
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "qc-review-thread-6"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        payload = result["__interrupt__"][0].value["artifact"]
        assert payload["id"]

        submission = {
            "tool": {"name": "qcReview", "tool_call_id": payload["id"]},
            "data": _valid_submission_data(),
        }
        asyncio.run(graph.ainvoke(Command(resume=submission), cfg))
        snapshot = graph.get_state(cfg)
        for accession in ["GSE11111", "GSE22222"]:
            dataset_steps = snapshot.values["datasets"][accession]["steps"]
            assert dataset_steps["review_quality_control"]["status"] == "completed"
            assert dataset_steps["quality_control"]["status"] == "running"


class TestQCStateStepBackfill:
    def test_old_checkpoints_get_review_step(self):
        legacy = json.dumps(
            {
                "accession": "GSE12345",
                "output_dir": "outputs/data/GSE12345",
                "steps": {"quality_control": {"status": "completed"}},
            }
        )
        dataset = DatasetQualityControlState.model_validate(json.loads(legacy))
        assert "review_quality_control" in dataset.steps
        assert dataset.steps["review_quality_control"].status == "not_started"
        # Existing step statuses are preserved.
        assert dataset.steps["quality_control"].status == "completed"

    def test_default_steps_include_review(self):
        dataset = DatasetQualityControlState(accession="GSE12345", output_dir="outputs/data/GSE12345")
        assert set(dataset.steps.keys()) == {"review_quality_control", "quality_control"}
