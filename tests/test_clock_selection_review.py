import asyncio
import json
import os

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import END, START, StateGraph
from langgraph.types import Command
from methylcurate.agent.graphs.benchmarking import build_benchmarking_graph
from methylcurate.agent.nodes.benchmarking import clock_selection_review_node
from methylcurate.agent.state.models import (
    BenchmarkingDatasetState,
    BenchmarkingIngestionConfig,
    BenchmarkingSubgraphState,
)
from methylcurate.contracts.clocks import (
    CLOCK_CATALOG,
    METHYLATION_CLOCK_NAMES,
    ClockSelectionSubmission,
    build_clock_selection_fields,
)
from methylcurate.utils.helper import check_step_completion, get_accession_codes
from pydantic import ValidationError


def _valid_submission_data():
    return {
        "action": "submit",
        "clocks": ["horvath2013", "hannum"],
    }


class TestClockSelectionContract:
    def test_valid_submission_round_trips(self):
        submission = ClockSelectionSubmission.model_validate(_valid_submission_data())
        assert submission.action == "submit"
        assert submission.clocks == ["horvath2013", "hannum"]

    def test_empty_clock_list_rejected(self):
        with pytest.raises(ValidationError):
            ClockSelectionSubmission.model_validate({"action": "submit", "clocks": []})

    def test_missing_clock_list_rejected(self):
        with pytest.raises(ValidationError):
            ClockSelectionSubmission.model_validate({"action": "submit"})

    def test_duplicate_clocks_rejected(self):
        data = _valid_submission_data()
        data["clocks"] = ["horvath2013", "horvath2013"]
        with pytest.raises(ValidationError):
            ClockSelectionSubmission.model_validate(data)

    def test_unknown_clock_rejected(self):
        data = _valid_submission_data()
        data["clocks"] = ["not_a_clock"]
        with pytest.raises(ValidationError):
            ClockSelectionSubmission.model_validate(data)

    def test_non_list_clocks_rejected(self):
        data = _valid_submission_data()
        data["clocks"] = "horvath2013"
        with pytest.raises(ValidationError):
            ClockSelectionSubmission.model_validate(data)

    def test_submission_model_dump_round_trips(self):
        submission = ClockSelectionSubmission.model_validate(_valid_submission_data())
        restored = ClockSelectionSubmission.model_validate(submission.model_dump())
        assert restored.clocks == submission.clocks

    def test_catalog_covers_every_clock(self):
        assert set(CLOCK_CATALOG.keys()) == set(METHYLATION_CLOCK_NAMES)
        assert len(METHYLATION_CLOCK_NAMES) == len(set(METHYLATION_CLOCK_NAMES))

    def test_build_clock_selection_fields_catalog_order(self):
        fields = build_clock_selection_fields()
        assert [field.id for field in fields] == list(METHYLATION_CLOCK_NAMES)
        for field in fields:
            assert field.checked is False
            assert field.label
            assert field.description

    def test_build_clock_selection_fields_preselects_case_insensitive(self):
        fields = build_clock_selection_fields(["horvath2013", "HANNUM"])
        checked = [field.id for field in fields if field.checked]
        assert checked == ["horvath2013", "hannum"]

    def test_build_clock_selection_fields_ignores_unknown_preselected(self):
        fields = build_clock_selection_fields(["horvath2013", "not_a_clock"])
        checked = [field.id for field in fields if field.checked]
        assert checked == ["horvath2013"]


def _make_benchmarking_state(tmp_path, *, accessions=None, clock_list=None):
    accessions = accessions or ["GSE12345"]
    datasets = {}
    for accession in accessions:
        dataset_path = os.path.join(str(tmp_path), accession)
        os.makedirs(dataset_path, exist_ok=True)
        datasets[accession] = BenchmarkingDatasetState(accession=accession, output_dir=dataset_path)
    return BenchmarkingSubgraphState(
        run_id="test-run",
        config=BenchmarkingIngestionConfig(output_root=str(tmp_path), accessions=accessions, clock_list=clock_list or []),
        messages=[
            HumanMessage(
                id="user-bench-1",
                content=f"run benchmarking on {', '.join(accessions)}",
            )
        ],
        datasets=datasets,
    )


def _build_review_only_graph():
    g = StateGraph(BenchmarkingSubgraphState)
    g.add_node("clock_selection_review_node", clock_selection_review_node)

    def route_after_review(state: BenchmarkingSubgraphState) -> str:
        if check_step_completion("review_clocks", state.datasets, get_accession_codes(state)):
            return END
        return "clock_selection_review_node"

    g.add_edge(START, "clock_selection_review_node")
    g.add_conditional_edges(
        "clock_selection_review_node",
        route_after_review,
        {END: END, "clock_selection_review_node": "clock_selection_review_node"},
    )
    return g.compile(checkpointer=InMemorySaver())


class TestClockSelectionReviewNode:
    def test_interrupts_with_selection_payload_and_resumes(self, tmp_path):
        state = _make_benchmarking_state(tmp_path)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "clock-selection-thread-1"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        interrupt_value = result["__interrupt__"][0].value
        assert interrupt_value["additional_kwargs"]["name"] == "clockSelection"
        payload = interrupt_value["artifact"]
        assert payload["title"] == "Aging Clock Selection"
        assert payload["actions"] == [{"id": "submit", "label": "Run selected clocks"}]
        assert [field["id"] for field in payload["fields"]] == list(METHYLATION_CLOCK_NAMES)
        # No clocks named in the request: nothing pre-checked.
        assert all(field["checked"] is False for field in payload["fields"])

        submission = {
            "tool": {"name": "clockSelection", "tool_call_id": payload["id"]},
            "data": _valid_submission_data(),
        }
        asyncio.run(graph.ainvoke(Command(resume=submission), cfg))

        snapshot = graph.get_state(cfg)
        values = snapshot.values
        assert values["config"]["clock_list"] == ["horvath2013", "hannum"]
        dataset_steps = values["datasets"]["GSE12345"]["steps"]
        assert dataset_steps["review_clocks"]["status"] == "completed"
        assert dataset_steps["retrieve_clocks"]["status"] == "running"

    def test_requested_clocks_prechecked_on_card(self, tmp_path):
        state = _make_benchmarking_state(tmp_path, clock_list=["horvath2013", "dnamphenoage"])
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "clock-selection-thread-2"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        payload = result["__interrupt__"][0].value["artifact"]
        checked = {field["id"] for field in payload["fields"] if field["checked"]}
        assert checked == {"horvath2013", "dnamphenoage"}

    def test_invalid_resume_re_interrupts_then_completes(self, tmp_path):
        state = _make_benchmarking_state(tmp_path)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "clock-selection-thread-3"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        payload = result["__interrupt__"][0].value["artifact"]

        # Free text re-interrupts.
        re_result = asyncio.run(graph.ainvoke(Command(resume="just use defaults"), cfg))
        assert "__interrupt__" in re_result
        assert re_result["__interrupt__"][0].value["additional_kwargs"]["name"] == "clockSelection"

        # Empty clock selection re-interrupts.
        empty_submission = {
            "tool": {"name": "clockSelection", "tool_call_id": payload["id"]},
            "data": {"action": "submit", "clocks": []},
        }
        re_result = asyncio.run(graph.ainvoke(Command(resume=empty_submission), cfg))
        assert "__interrupt__" in re_result
        re_payload = re_result["__interrupt__"][0].value["artifact"]
        assert re_payload["id"] == payload["id"]

        # A valid submission then completes the review.
        good_submission = {
            "tool": {"name": "clockSelection", "tool_call_id": payload["id"]},
            "data": _valid_submission_data(),
        }
        asyncio.run(graph.ainvoke(Command(resume=good_submission), cfg))
        snapshot = graph.get_state(cfg)
        dataset_steps = snapshot.values["datasets"]["GSE12345"]["steps"]
        assert dataset_steps["review_clocks"]["status"] == "completed"

    def test_three_invalid_submissions_raise(self, tmp_path):
        state = _make_benchmarking_state(tmp_path)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "clock-selection-thread-4"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result

        asyncio.run(graph.ainvoke(Command(resume="nope"), cfg))
        asyncio.run(graph.ainvoke(Command(resume="still nope"), cfg))
        with pytest.raises(ValidationError):
            asyncio.run(graph.ainvoke(Command(resume="third strike"), cfg))

    def test_skips_interrupt_when_review_already_completed(self, tmp_path):
        state = _make_benchmarking_state(tmp_path)
        for dataset in state.datasets.values():
            dataset.steps["review_clocks"].status = "completed"
            dataset.steps["retrieve_clocks"].status = "completed"
            dataset.steps["make_predictions"].status = "completed"
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "clock-selection-thread-5"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" not in result

    def test_review_covers_multiple_accessions(self, tmp_path):
        state = _make_benchmarking_state(tmp_path, accessions=["GSE11111", "GSE22222"])
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "clock-selection-thread-6"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        payload = result["__interrupt__"][0].value["artifact"]
        assert payload["id"]

        submission = {
            "tool": {"name": "clockSelection", "tool_call_id": payload["id"]},
            "data": _valid_submission_data(),
        }
        asyncio.run(graph.ainvoke(Command(resume=submission), cfg))
        snapshot = graph.get_state(cfg)
        for accession in ["GSE11111", "GSE22222"]:
            dataset_steps = snapshot.values["datasets"][accession]["steps"]
            assert dataset_steps["review_clocks"]["status"] == "completed"
            assert dataset_steps["retrieve_clocks"]["status"] == "running"
        assert snapshot.values["config"]["clock_list"] == ["horvath2013", "hannum"]


class TestBenchmarkingStateSteps:
    def test_old_checkpoints_get_review_step(self):
        legacy = json.dumps(
            {
                "accession": "GSE12345",
                "output_dir": "outputs/analysis/GSE12345",
                "steps": {"retrieve_clocks": {"status": "completed"}, "make_predictions": {"status": "completed"}},
            }
        )
        dataset = BenchmarkingDatasetState.model_validate(json.loads(legacy))
        assert "review_clocks" in dataset.steps
        assert dataset.steps["review_clocks"].status == "not_started"
        # Existing step statuses are preserved.
        assert dataset.steps["retrieve_clocks"].status == "completed"
        assert dataset.steps["make_predictions"].status == "completed"

    def test_default_steps_include_review(self):
        dataset = BenchmarkingDatasetState(accession="GSE12345", output_dir="outputs/analysis/GSE12345")
        assert set(dataset.steps.keys()) == {"review_clocks", "retrieve_clocks", "make_predictions"}

    def test_clock_list_is_optional(self):
        config = BenchmarkingIngestionConfig(output_root=os.getcwd(), accessions=["GSE12345"])
        assert config.clock_list == []


class TestBenchmarkingGraphStructure:
    def test_graph_contains_selection_node(self):
        g = build_benchmarking_graph()
        expected_nodes = {
            "clock_selection_review_node",
            "clock_retrieval_node",
            "clock_prediction_node",
            "prediction_summarization_node",
        }
        assert expected_nodes.issubset(set(g.nodes.keys()))
        assert len(g.nodes) == 4

    def test_graph_starts_at_selection_review(self):
        g = build_benchmarking_graph()
        edges = [tuple(edge) for edge in g.edges]
        start_edges = [target for source, target in edges if source == "__start__"]
        assert start_edges == ["clock_selection_review_node"]
        selection_edges = [target for source, target in edges if source == "clock_selection_review_node"]
        assert selection_edges == ["clock_retrieval_node"]
