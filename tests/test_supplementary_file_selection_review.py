import asyncio
import os
from datetime import UTC, datetime

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import START, StateGraph
from langgraph.types import Command
from methylcurate.agent.nodes.geo import download as download_module
from methylcurate.agent.nodes.geo.download import (
    SUPPLEMENTARY_SELECTION_DESCRIPTION,
    SUPPLEMENTARY_SELECTION_DESCRIPTION_RANKED,
    SUPPLEMENTARY_SELECTION_TITLE,
    _build_supplementary_selection_review_id,
    check_data_presence,
)
from methylcurate.agent.state.models import (
    GeoDatasetState,
    GEOIngestionConfig,
    GeoIngestionSubgraphState,
)
from methylcurate.contracts.common import ArtifactRef
from methylcurate.contracts.geo import (
    SupplementaryFileRank,
    SupplementaryFileRanking,
    SupplementaryFileSelectionSubmission,
    build_supplementary_file_options,
)
from pydantic import ValidationError

SUPPLEMENTARY_FILES = [
    "https://ftp.ncbi.nlm.nih.gov/geo/GSE12345/suppl/GSE12345_proc.csv",
    "https://ftp.ncbi.nlm.nih.gov/geo/GSE12345/suppl/GSE12345_beta.txt.gz",
]


def _valid_confirm_data():
    return {"action": "confirm", "selections": ["GSE12345_beta.txt.gz"]}


class TestSupplementaryFileSelectionContract:
    def test_valid_confirm_round_trips(self):
        submission = SupplementaryFileSelectionSubmission.model_validate(_valid_confirm_data())
        assert submission.action == "confirm"
        assert submission.selections == ["GSE12345_beta.txt.gz"]

    def test_valid_skip_round_trips(self):
        submission = SupplementaryFileSelectionSubmission.model_validate({"action": "skip"})
        assert submission.action == "skip"
        assert submission.selections == []

    def test_confirm_with_empty_selections_rejected(self):
        with pytest.raises(ValidationError):
            SupplementaryFileSelectionSubmission.model_validate({"action": "confirm", "selections": []})

    def test_confirm_with_missing_selections_rejected(self):
        with pytest.raises(ValidationError):
            SupplementaryFileSelectionSubmission.model_validate({"action": "confirm"})

    def test_skip_with_selections_rejected(self):
        with pytest.raises(ValidationError):
            SupplementaryFileSelectionSubmission.model_validate({"action": "skip", "selections": ["GSE12345_beta.txt.gz"]})

    def test_duplicate_selections_rejected(self):
        data = _valid_confirm_data()
        data["selections"] = ["GSE12345_beta.txt.gz", "GSE12345_beta.txt.gz"]
        with pytest.raises(ValidationError):
            SupplementaryFileSelectionSubmission.model_validate(data)

    def test_unknown_action_rejected(self):
        with pytest.raises(ValidationError):
            SupplementaryFileSelectionSubmission.model_validate({"action": "maybe", "selections": ["GSE12345_beta.txt.gz"]})

    def test_non_list_selections_rejected(self):
        data = _valid_confirm_data()
        data["selections"] = "GSE12345_beta.txt.gz"
        with pytest.raises(ValidationError):
            SupplementaryFileSelectionSubmission.model_validate(data)

    def test_submission_model_dump_round_trips(self):
        submission = SupplementaryFileSelectionSubmission.model_validate(_valid_confirm_data())
        restored = SupplementaryFileSelectionSubmission.model_validate(submission.model_dump())
        assert restored.action == submission.action
        assert restored.selections == submission.selections

    def test_build_options_uses_sorted_basenames(self):
        options = build_supplementary_file_options(SUPPLEMENTARY_FILES)
        assert [option.id for option in options] == ["GSE12345_beta.txt.gz", "GSE12345_proc.csv"]
        assert all(option.label == option.id for option in options)
        assert all(option.description is None for option in options)


class TestSupplementarySelectionReviewId:
    def test_review_id_is_deterministic(self, tmp_path):
        state = _make_geo_state(tmp_path)
        first = _build_supplementary_selection_review_id(state, "GSE12345")
        second = _build_supplementary_selection_review_id(state, "GSE12345")
        assert first == second

    def test_review_id_depends_on_run_id(self, tmp_path):
        state = _make_geo_state(tmp_path, run_id="run-a")
        other = _make_geo_state(tmp_path, run_id="run-b")
        assert _build_supplementary_selection_review_id(state, "GSE12345") != _build_supplementary_selection_review_id(other, "GSE12345")

    def test_review_id_depends_on_accession_code(self, tmp_path):
        state = _make_geo_state(tmp_path)
        assert _build_supplementary_selection_review_id(state, "GSE12345") != _build_supplementary_selection_review_id(state, "GSE67890")


def _make_geo_state(
    tmp_path,
    *,
    run_id="test-run",
    matrix_bytes=100,
    supplementary_files=None,
    accessions=None,
    rank_supplementary_files=False,
):
    accession_codes = accessions or ["GSE12345"]
    datasets = {}
    artifacts = []
    for accession_code in accession_codes:
        dataset_path = os.path.join(str(tmp_path), accession_code)
        os.makedirs(dataset_path, exist_ok=True)
        dataset = GeoDatasetState(accession=accession_code, output_dir=dataset_path)
        dataset.steps["download_soft"].status = "completed"
        dataset.steps["check_valid_dataset"].status = "running"
        dataset.supplementary_files = list(SUPPLEMENTARY_FILES) if supplementary_files is None else list(supplementary_files)
        datasets[accession_code] = dataset

        matrix_path = os.path.join(dataset_path, "preqc_methylation_data.feather")
        with open(matrix_path, "wb") as f:
            f.write(b"x" * matrix_bytes)
        artifacts.append(
            ArtifactRef(
                path=matrix_path,
                kind="preqc_methylation_data",
                accession_code=accession_code,
            )
        )
    config = GEOIngestionConfig(
        output_root=str(tmp_path),
        accessions=accession_codes,
        artifacts=artifacts,
        rank_supplementary_files=rank_supplementary_files,
    )
    return GeoIngestionSubgraphState(
        run_id=run_id,
        config=config,
        messages=[
            HumanMessage(
                id="user-geo-1",
                content=f"download {', '.join(accession_codes)}",
                additional_kwargs={"created_at": datetime.now(UTC).isoformat()},
            )
        ],
        datasets=datasets,
    )


def _build_review_only_graph():
    g = StateGraph(GeoIngestionSubgraphState)
    g.add_node("check_data_presence", check_data_presence)
    g.add_edge(START, "check_data_presence")
    return g.compile(checkpointer=InMemorySaver())


def _fake_parallel_downloads(captured=None):
    def _parallel_downloads(accession_code, selections, destdir):
        if captured is not None:
            captured["accession_code"] = accession_code
            captured["selections"] = selections
            captured["destdir"] = destdir
        return {"artifacts": []}

    return _parallel_downloads


class TestSupplementaryFileSelectionNode:
    def test_interrupts_with_typed_payload_and_resumes_on_confirm(self, tmp_path, monkeypatch):
        monkeypatch.setattr(download_module, "parallel_downloads", _fake_parallel_downloads())
        state = _make_geo_state(tmp_path)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "supp-selection-thread-1"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        interrupt_value = result["__interrupt__"][0].value
        assert interrupt_value["additional_kwargs"]["name"] == "geoSupplementaryFileSelection"
        payload = interrupt_value["artifact"]
        assert payload["title"] == SUPPLEMENTARY_SELECTION_TITLE
        assert payload["description"] == SUPPLEMENTARY_SELECTION_DESCRIPTION
        assert payload["actions"] == [
            {"id": "skip", "label": "Skip this dataset"},
            {"id": "confirm", "label": "Confirm selection"},
        ]
        assert [option["id"] for option in payload["options"]] == ["GSE12345_beta.txt.gz", "GSE12345_proc.csv"]

        submission = {
            "tool": {"name": "geoSupplementaryFileSelection", "tool_call_id": payload["id"]},
            "data": _valid_confirm_data(),
        }
        asyncio.run(graph.ainvoke(Command(resume=submission), cfg))

        snapshot = graph.get_state(cfg)
        dataset = snapshot.values["datasets"]["GSE12345"]
        assert dataset["steps"]["check_valid_dataset"]["status"] == "completed"
        assert dataset["steps"]["extract_metadata_schema"]["status"] == "running"
        assert dataset["is_valid_dataset"] is True

    def test_confirm_resume_passes_selected_file_paths_to_download(self, tmp_path, monkeypatch):
        captured = {}
        monkeypatch.setattr(download_module, "parallel_downloads", _fake_parallel_downloads(captured))
        state = _make_geo_state(tmp_path)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "supp-selection-thread-2"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        payload = result["__interrupt__"][0].value["artifact"]

        submission = {
            "tool": {"name": "geoSupplementaryFileSelection", "tool_call_id": payload["id"]},
            "data": {"action": "confirm", "selections": ["GSE12345_proc.csv"]},
        }
        asyncio.run(graph.ainvoke(Command(resume=submission), cfg))

        assert captured["accession_code"] == "GSE12345"
        assert captured["selections"] == [SUPPLEMENTARY_FILES[0]]
        assert captured["destdir"] == os.path.join(str(tmp_path), "GSE12345")

    def test_skip_resume_cancels_downstream_steps(self, tmp_path, monkeypatch):
        monkeypatch.setattr(download_module, "parallel_downloads", _fake_parallel_downloads())
        state = _make_geo_state(tmp_path)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "supp-selection-thread-3"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        payload = result["__interrupt__"][0].value["artifact"]

        submission = {
            "tool": {"name": "geoSupplementaryFileSelection", "tool_call_id": payload["id"]},
            "data": {"action": "skip", "selections": []},
        }
        asyncio.run(graph.ainvoke(Command(resume=submission), cfg))

        snapshot = graph.get_state(cfg)
        dataset = snapshot.values["datasets"]["GSE12345"]
        assert dataset["status"] == "completed"
        assert dataset["steps"]["check_valid_dataset"]["status"] == "completed"
        assert dataset["steps"]["extract_metadata_schema"]["status"] == "canceled"
        assert dataset["steps"]["refine_metadata_schema"]["status"] == "canceled"
        assert dataset["steps"]["extract_data"]["status"] == "canceled"
        assert dataset["steps"]["supplementary_file_check"]["status"] == "canceled"
        assert any("user chose to skip" in error for error in dataset["errors"])

    def test_interrupt_payload_id_is_deterministic_across_graphs(self, tmp_path):
        state = _make_geo_state(tmp_path)
        first_graph = _build_review_only_graph()
        second_graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "supp-selection-thread-4"}}
        cfg2 = {"configurable": {"thread_id": "supp-selection-thread-5"}}

        first_payload = asyncio.run(first_graph.ainvoke(state, cfg))
        second_payload = asyncio.run(second_graph.ainvoke(state, cfg2))

        first_id = first_payload["__interrupt__"][0].value["artifact"]["id"]
        second_id = second_payload["__interrupt__"][0].value["artifact"]["id"]
        assert first_id == second_id
        assert first_id == _build_supplementary_selection_review_id(state, "GSE12345")

    def test_invalid_resume_re_interrupts_then_completes(self, tmp_path, monkeypatch):
        monkeypatch.setattr(download_module, "parallel_downloads", _fake_parallel_downloads())
        state = _make_geo_state(tmp_path)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "supp-selection-thread-6"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        payload = result["__interrupt__"][0].value["artifact"]

        # Free text re-interrupts.
        re_result = asyncio.run(graph.ainvoke(Command(resume="just pick something"), cfg))
        assert "__interrupt__" in re_result
        assert re_result["__interrupt__"][0].value["additional_kwargs"]["name"] == "geoSupplementaryFileSelection"

        # Confirm with no selections re-interrupts.
        empty_submission = {
            "tool": {"name": "geoSupplementaryFileSelection", "tool_call_id": payload["id"]},
            "data": {"action": "confirm", "selections": []},
        }
        re_result = asyncio.run(graph.ainvoke(Command(resume=empty_submission), cfg))
        assert "__interrupt__" in re_result
        re_payload = re_result["__interrupt__"][0].value["artifact"]
        assert re_payload["id"] == payload["id"]

        # A valid submission then completes the review.
        good_submission = {
            "tool": {"name": "geoSupplementaryFileSelection", "tool_call_id": payload["id"]},
            "data": _valid_confirm_data(),
        }
        asyncio.run(graph.ainvoke(Command(resume=good_submission), cfg))
        snapshot = graph.get_state(cfg)
        dataset = snapshot.values["datasets"]["GSE12345"]
        assert dataset["steps"]["check_valid_dataset"]["status"] == "completed"

    def test_unknown_option_selection_re_interrupts_then_completes(self, tmp_path, monkeypatch):
        monkeypatch.setattr(download_module, "parallel_downloads", _fake_parallel_downloads())
        state = _make_geo_state(tmp_path)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "supp-selection-thread-6b"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        payload = result["__interrupt__"][0].value["artifact"]

        # Selections that match no offered file re-interrupt.
        unknown_submission = {
            "tool": {"name": "geoSupplementaryFileSelection", "tool_call_id": payload["id"]},
            "data": {"action": "confirm", "selections": ["not_a_real_file.txt"]},
        }
        re_result = asyncio.run(graph.ainvoke(Command(resume=unknown_submission), cfg))
        assert "__interrupt__" in re_result
        assert re_result["__interrupt__"][0].value["artifact"]["id"] == payload["id"]

        # A valid submission then completes the review.
        good_submission = {
            "tool": {"name": "geoSupplementaryFileSelection", "tool_call_id": payload["id"]},
            "data": _valid_confirm_data(),
        }
        asyncio.run(graph.ainvoke(Command(resume=good_submission), cfg))
        snapshot = graph.get_state(cfg)
        dataset = snapshot.values["datasets"]["GSE12345"]
        assert dataset["steps"]["check_valid_dataset"]["status"] == "completed"

    def test_three_invalid_submissions_raise(self, tmp_path):
        state = _make_geo_state(tmp_path)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "supp-selection-thread-7"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result

        asyncio.run(graph.ainvoke(Command(resume="nope"), cfg))
        asyncio.run(graph.ainvoke(Command(resume="still nope"), cfg))
        with pytest.raises(ValidationError):
            asyncio.run(graph.ainvoke(Command(resume="third strike"), cfg))

    def test_no_interrupt_when_matrix_has_data(self, tmp_path):
        state = _make_geo_state(tmp_path, matrix_bytes=4096)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "supp-selection-thread-8"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" not in result

        snapshot = graph.get_state(cfg)
        dataset = snapshot.values["datasets"]["GSE12345"]
        assert dataset["steps"]["check_valid_dataset"]["status"] == "completed"
        assert dataset["steps"]["extract_metadata_schema"]["status"] == "running"
        assert dataset["is_valid_dataset"] is True

    def test_no_supplementary_files_fails_without_interrupt(self, tmp_path):
        state = _make_geo_state(tmp_path, supplementary_files=[])
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "supp-selection-thread-9"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" not in result

        snapshot = graph.get_state(cfg)
        dataset = snapshot.values["datasets"]["GSE12345"]
        assert dataset["status"] == "completed"
        assert dataset["steps"]["check_valid_dataset"]["status"] == "failed"
        assert dataset["steps"]["extract_metadata_schema"]["status"] == "canceled"
        assert any("does not appear to have any GSM samples with data tables" in error for error in dataset["errors"])

    def test_interrupt_covers_only_first_pending_accession(self, tmp_path, monkeypatch):
        monkeypatch.setattr(download_module, "parallel_downloads", _fake_parallel_downloads())
        state = _make_geo_state(
            tmp_path,
            accessions=["GSE11111", "GSE22222"],
        )
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "supp-selection-thread-10"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        payload = result["__interrupt__"][0].value["artifact"]
        assert payload["id"] == _build_supplementary_selection_review_id(state, "GSE11111")
        assert [option["id"] for option in payload["options"]] == ["GSE12345_beta.txt.gz", "GSE12345_proc.csv"]


def _ranking_for_supplementary_files(accession_code, sniff_bytes=None):
    """A fake ranking that deliberately differs from alphabetical order."""
    return SupplementaryFileRanking(
        accession=accession_code,
        ranks=[
            SupplementaryFileRank(
                id="GSE12345_proc.csv",
                url=SUPPLEMENTARY_FILES[0],
                size_bytes=250_000_000,
                category="beta_like",
                score=1.0,
                reasons=["probe IDs detected in the first column"],
                sniffed=True,
            ),
            SupplementaryFileRank(
                id="GSE12345_beta.txt.gz",
                url=SUPPLEMENTARY_FILES[1],
                size_bytes=900_000_000,
                category="signal_intensities",
                score=0.05,
                reasons=["header contains methylated/unmethylated signal columns"],
                sniffed=True,
            ),
        ],
    )


class TestRankedSupplementarySelectionNode:
    def test_ranking_orders_options_and_adds_hints(self, tmp_path, monkeypatch):
        ranking_calls = []

        def _fake_rank(accession_code, urls, sniff_bytes=65536):
            ranking_calls.append((accession_code, list(urls), sniff_bytes))
            return _ranking_for_supplementary_files(accession_code)

        monkeypatch.setattr(download_module, "rank_supplementary_files", _fake_rank)
        monkeypatch.setattr(download_module, "parallel_downloads", _fake_parallel_downloads())
        state = _make_geo_state(tmp_path, rank_supplementary_files=True)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "supp-ranked-thread-1"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        payload = result["__interrupt__"][0].value["artifact"]

        assert ranking_calls[0][0] == "GSE12345"
        assert ranking_calls[0][1] == SUPPLEMENTARY_FILES
        assert ranking_calls[0][2] == 65536
        assert [option["id"] for option in payload["options"]] == ["GSE12345_proc.csv", "GSE12345_beta.txt.gz"]
        assert all(option["description"] for option in payload["options"])
        assert "probe IDs detected" in payload["options"][0]["description"]
        assert payload["description"] == SUPPLEMENTARY_SELECTION_DESCRIPTION_RANKED

    def test_ranked_confirm_resume_downloads_ranked_top_choice(self, tmp_path, monkeypatch):
        captured = {}
        monkeypatch.setattr(download_module, "rank_supplementary_files", _ranking_for_supplementary_files)
        monkeypatch.setattr(download_module, "parallel_downloads", _fake_parallel_downloads(captured))
        state = _make_geo_state(tmp_path, rank_supplementary_files=True)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "supp-ranked-thread-2"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        payload = result["__interrupt__"][0].value["artifact"]

        submission = {
            "tool": {"name": "geoSupplementaryFileSelection", "tool_call_id": payload["id"]},
            "data": {"action": "confirm", "selections": ["GSE12345_proc.csv"]},
        }
        asyncio.run(graph.ainvoke(Command(resume=submission), cfg))

        assert captured["selections"] == [SUPPLEMENTARY_FILES[0]]
        snapshot = graph.get_state(cfg)
        dataset = snapshot.values["datasets"]["GSE12345"]
        assert dataset["steps"]["check_valid_dataset"]["status"] == "completed"
        assert dataset["is_valid_dataset"] is True

    def test_ranking_failure_falls_back_to_unranked_card(self, tmp_path, monkeypatch):
        def _broken_rank(accession_code, urls, sniff_bytes=65536):
            raise RuntimeError("network down")

        monkeypatch.setattr(download_module, "rank_supplementary_files", _broken_rank)
        monkeypatch.setattr(download_module, "parallel_downloads", _fake_parallel_downloads())
        state = _make_geo_state(tmp_path, rank_supplementary_files=True)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "supp-ranked-thread-3"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        payload = result["__interrupt__"][0].value["artifact"]

        assert [option["id"] for option in payload["options"]] == ["GSE12345_beta.txt.gz", "GSE12345_proc.csv"]
        assert payload["description"] == SUPPLEMENTARY_SELECTION_DESCRIPTION

        submission = {
            "tool": {"name": "geoSupplementaryFileSelection", "tool_call_id": payload["id"]},
            "data": {"action": "confirm", "selections": ["GSE12345_beta.txt.gz"]},
        }
        asyncio.run(graph.ainvoke(Command(resume=submission), cfg))
        snapshot = graph.get_state(cfg)
        dataset = snapshot.values["datasets"]["GSE12345"]
        assert dataset["steps"]["check_valid_dataset"]["status"] == "completed"
        assert any("ranking failed" in warning for warning in dataset["warnings"])

    def test_flag_disabled_does_not_rank(self, tmp_path, monkeypatch):
        def _unexpected_rank(accession_code, urls, sniff_bytes=65536):
            raise AssertionError("ranking must not run when disabled")

        monkeypatch.setattr(download_module, "rank_supplementary_files", _unexpected_rank)
        monkeypatch.setattr(download_module, "parallel_downloads", _fake_parallel_downloads())
        state = _make_geo_state(tmp_path)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"thread_id": "supp-ranked-thread-4"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        payload = result["__interrupt__"][0].value["artifact"]
        assert [option["id"] for option in payload["options"]] == ["GSE12345_beta.txt.gz", "GSE12345_proc.csv"]
        assert payload["description"] == SUPPLEMENTARY_SELECTION_DESCRIPTION


class TestGeoRankingEnvFlags:
    def _make_state(self, tmp_path, params=None, run_id="run-1"):
        from methylcurate.agent.state.utils import make_geo_ingestion_state

        params = {"output_root": str(tmp_path), "accessions": ["GSE12345"], **(params or {})}
        return make_geo_ingestion_state(run_id, params)

    def test_default_is_enabled(self, tmp_path, monkeypatch):
        monkeypatch.delenv("MC_GEO_RANK_SUPPLEMENTARY_FILES", raising=False)
        monkeypatch.delenv("MC_GEO_SUPPLEMENTARY_SNIFF_BYTES", raising=False)
        state = self._make_state(tmp_path)
        assert state.config.rank_supplementary_files is True
        assert state.config.supplementary_sniff_bytes == 65536

    def test_env_flag_enables_ranking(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MC_GEO_RANK_SUPPLEMENTARY_FILES", "true")
        state = self._make_state(tmp_path)
        assert state.config.rank_supplementary_files is True

    def test_env_flag_false_keeps_disabled(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MC_GEO_RANK_SUPPLEMENTARY_FILES", "false")
        state = self._make_state(tmp_path)
        assert state.config.rank_supplementary_files is False

    def test_params_override_env_flag(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MC_GEO_RANK_SUPPLEMENTARY_FILES", "true")
        state = self._make_state(tmp_path, {"rank_supplementary_files": False})
        assert state.config.rank_supplementary_files is False

    def test_params_override_env_flag_to_enable(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MC_GEO_RANK_SUPPLEMENTARY_FILES", "false")
        state = self._make_state(tmp_path, {"rank_supplementary_files": True})
        assert state.config.rank_supplementary_files is True

    def test_env_sniff_bytes_is_parsed(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MC_GEO_SUPPLEMENTARY_SNIFF_BYTES", "131072")
        state = self._make_state(tmp_path)
        assert state.config.supplementary_sniff_bytes == 131072

    def test_invalid_env_sniff_bytes_falls_back_to_default(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MC_GEO_SUPPLEMENTARY_SNIFF_BYTES", "not-a-number")
        state = self._make_state(tmp_path)
        assert state.config.supplementary_sniff_bytes == 65536
