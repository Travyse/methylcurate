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
    _decision_cache_source_labels,
    _try_load_decision_cache_entry,
    disease_harmonization_node,
    disease_harmonization_review_node,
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
    HarmonizationDecisionCacheEntry,
    HarmonizationReviewDecision,
    LabelMappingSet,
    MondoMapping,
    OntologySearchEntry,
)
from methylcurate.tools.harmonize import (
    compute_labels_sha256,
    load_harmonization_decision_cache,
    save_harmonization_decision_cache,
)

ACCESSION = "GSE38608"
FIELD_NAME = "disease status"
SOURCE_LABELS = ["breast cancer (tumor)", "weird value"]
PROVIDER = "ollama"
MODEL = "test-model"


class _RaisingLLM:
    """A fake LLM client that fails loudly if the replay path ever calls it."""

    def __init__(self, config: LLMConfig):
        self.config = config

    async def acall_structured(self, *args, **kwargs):
        raise AssertionError("LLM was called during a decision cache replay")


def _llm_config(reuse: bool = True) -> LLMConfig:
    return LLMConfig(provider=PROVIDER, model=MODEL, reuse_harmonization_decisions=reuse)


def _fake_deps(cache_root: str, reuse: bool = True) -> Deps:
    return Deps(llm=_RaisingLLM(_llm_config(reuse)), provenance=None, token_tracker=None, cache_root=cache_root)


def _make_cache_entry(**overrides) -> HarmonizationDecisionCacheEntry:
    guessed = LabelMappingSet(
        mappings=[
            BestGuessMapping(ontology="best_guess", source_label="breast cancer (tumor)", target_label="breast cancer"),
            BestGuessMapping(ontology="best_guess", source_label="weird value", target_label="weird value"),
        ]
    )
    selection = LabelMappingSet(
        mappings=[
            MondoMapping(
                ontology="mondo",
                source_label="breast cancer",
                target_label="breast carcinoma",
                ontology_id="MONDO:0007254",
            ),
            BestGuessMapping(ontology="best_guess", source_label="weird value", target_label="weird value"),
        ]
    )
    candidates = {
        "breast cancer": [
            OntologySearchEntry(ontology="mondo", id="MONDO:0007254", label="breast carcinoma"),
        ]
    }
    approved = ApprovedLabelMappingSet(
        mappings=[
            ApprovedMapping(
                source_label="breast cancer (tumor)",
                interpreted_concept="breast cancer",
                standardized_term="breast carcinoma",
                ontology_id="MONDO:0007254",
                ontology="mondo",
                match_type="ontology_match",
                review_status="approved",
            ),
            ApprovedMapping(
                source_label="weird value",
                interpreted_concept=None,
                standardized_term="weird value",
                ontology_id=None,
                ontology="best_guess",
                match_type="llm_fallback",
                review_status="approved",
            ),
        ]
    )
    decisions = [
        HarmonizationReviewDecision(accession_code=ACCESSION, source_label="breast cancer (tumor)", decision="approve"),
        HarmonizationReviewDecision(accession_code=ACCESSION, source_label="weird value", decision="approve"),
    ]
    payload = {
        "model": MODEL,
        "provider": PROVIDER,
        "accession_code": ACCESSION,
        "concept": "disease",
        "field_name": FIELD_NAME,
        "labels_sha256": compute_labels_sha256(ACCESSION, "disease", FIELD_NAME, SOURCE_LABELS),
        "created_at": datetime.now(UTC).isoformat(),
        "origin_run_id": "origin-run",
        "guessed": guessed,
        "selection": selection,
        "candidates": candidates,
        "approved": approved,
        "decisions": decisions,
    }
    payload.update(overrides)
    return HarmonizationDecisionCacheEntry.model_validate(payload)


class TestDecisionCacheTool:
    def test_save_then_load_hits(self, tmp_path):
        entry = _make_cache_entry()
        save_harmonization_decision_cache(str(tmp_path), entry)
        loaded = load_harmonization_decision_cache(
            str(tmp_path),
            model=MODEL,
            provider=PROVIDER,
            accession_code=ACCESSION,
            concept="disease",
            field_name=FIELD_NAME,
            source_labels=SOURCE_LABELS,
        )
        assert loaded is not None
        assert loaded.labels_sha256 == entry.labels_sha256
        assert loaded.selection.mappings[0].ontology_id == "MONDO:0007254"
        assert len(loaded.decisions) == 2
        assert isinstance(loaded.candidates["breast cancer"][0], OntologySearchEntry)

    def test_different_model_misses(self, tmp_path):
        save_harmonization_decision_cache(str(tmp_path), _make_cache_entry())
        loaded = load_harmonization_decision_cache(
            str(tmp_path),
            model="other-model",
            provider=PROVIDER,
            accession_code=ACCESSION,
            concept="disease",
            field_name=FIELD_NAME,
            source_labels=SOURCE_LABELS,
        )
        assert loaded is None

    def test_different_labels_miss(self, tmp_path):
        save_harmonization_decision_cache(str(tmp_path), _make_cache_entry())
        loaded = load_harmonization_decision_cache(
            str(tmp_path),
            model=MODEL,
            provider=PROVIDER,
            accession_code=ACCESSION,
            concept="disease",
            field_name=FIELD_NAME,
            source_labels=["breast cancer (tumor)", "weird value", "new label"],
        )
        assert loaded is None

    def test_corrupt_file_misses(self, tmp_path):
        save_harmonization_decision_cache(str(tmp_path), _make_cache_entry())
        cache_file = tmp_path / f"{PROVIDER}__{MODEL}" / f"{ACCESSION}__disease__{_make_cache_entry().labels_sha256[:16]}.json"
        cache_file.write_text("{not json")
        loaded = load_harmonization_decision_cache(
            str(tmp_path),
            model=MODEL,
            provider=PROVIDER,
            accession_code=ACCESSION,
            concept="disease",
            field_name=FIELD_NAME,
            source_labels=SOURCE_LABELS,
        )
        assert loaded is None

    def test_two_models_coexist_in_shared_cache(self, tmp_path):
        entry_one = _make_cache_entry()
        entry_two = _make_cache_entry(model="second-model", provider="openai")
        save_harmonization_decision_cache(str(tmp_path), entry_one)
        save_harmonization_decision_cache(str(tmp_path), entry_two)

        loaded_one = load_harmonization_decision_cache(
            str(tmp_path),
            model=MODEL,
            provider=PROVIDER,
            accession_code=ACCESSION,
            concept="disease",
            field_name=FIELD_NAME,
            source_labels=SOURCE_LABELS,
        )
        loaded_two = load_harmonization_decision_cache(
            str(tmp_path),
            model="second-model",
            provider="openai",
            accession_code=ACCESSION,
            concept="disease",
            field_name=FIELD_NAME,
            source_labels=SOURCE_LABELS,
        )
        assert loaded_one is not None and loaded_one.model == MODEL
        assert loaded_two is not None and loaded_two.model == "second-model"

    def test_model_names_are_path_sanitized(self, tmp_path):
        entry = _make_cache_entry(model="qwen3.5:397b/cloud")
        path = save_harmonization_decision_cache(str(tmp_path), entry)
        assert "qwen3.5:397b" not in path
        assert "/" not in os.path.basename(path)
        loaded = load_harmonization_decision_cache(
            str(tmp_path),
            model="qwen3.5:397b/cloud",
            provider=PROVIDER,
            accession_code=ACCESSION,
            concept="disease",
            field_name=FIELD_NAME,
            source_labels=SOURCE_LABELS,
        )
        assert loaded is not None

    def test_save_overwrites_atomically(self, tmp_path):
        entry = _make_cache_entry(origin_run_id="run-1")
        save_harmonization_decision_cache(str(tmp_path), entry)
        entry_two = _make_cache_entry(origin_run_id="run-2")
        save_harmonization_decision_cache(str(tmp_path), entry_two)
        loaded = load_harmonization_decision_cache(
            str(tmp_path),
            model=MODEL,
            provider=PROVIDER,
            accession_code=ACCESSION,
            concept="disease",
            field_name=FIELD_NAME,
            source_labels=SOURCE_LABELS,
        )
        assert loaded is not None
        assert loaded.origin_run_id == "run-2"
        model_dir = tmp_path / f"{PROVIDER}__{MODEL}"
        assert not any(name.endswith(".tmp") for name in os.listdir(model_dir))


def _write_mapping_artifacts(output_dir: str) -> list[ArtifactRef]:
    """Write the metadata/protocol artifacts the disease mapping node requires."""
    harmonization_dir = os.path.join(output_dir, "harmonization")
    os.makedirs(harmonization_dir, exist_ok=True)
    sample_metadata_path = os.path.join(output_dir, "sample_metadata.csv")
    df = pd.DataFrame({"Disease_Status": SOURCE_LABELS}, index=[f"S{i}" for i in range(len(SOURCE_LABELS))])
    df.to_csv(sample_metadata_path)
    metadata_cache_path = os.path.join(output_dir, "metadata_cache.json")
    with open(metadata_cache_path, "w") as f:
        json.dump({"dataset_metadata": {"title": "Test", "summary": "Test", "overall_design": "Test"}}, f)
    protocol_path = os.path.join(output_dir, "protocol.json")
    with open(protocol_path, "w") as f:
        json.dump(
            {
                "disease_status": {
                    "status": "present",
                    "extraction": {"field_name": FIELD_NAME},
                }
            },
            f,
        )
    return [
        ArtifactRef.model_validate({"accession_code": ACCESSION, "path": sample_metadata_path, "kind": "dataset_metadata"}),
        ArtifactRef.model_validate({"accession_code": ACCESSION, "path": metadata_cache_path, "kind": "metadata_cache"}),
        ArtifactRef.model_validate({"accession_code": ACCESSION, "path": protocol_path, "kind": "metadata_extraction_protocol"}),
    ]


def _make_mapping_state(output_root: str, artifacts: list[ArtifactRef]) -> HarmonizationSubgraphState:
    dataset_dir = os.path.join(output_root, ACCESSION)
    dataset = HarmonizationDatasetState.model_validate({"accession": ACCESSION, "output_dir": dataset_dir})
    dataset.steps["map_disease_labels_to_ontology"].status = "running"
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


class TestMappingNodeCacheReplay:
    def test_cache_hit_replays_without_llm(self, tmp_path):
        artifacts = _write_mapping_artifacts(str(tmp_path / ACCESSION))
        state = _make_mapping_state(str(tmp_path), artifacts)
        save_harmonization_decision_cache(str(tmp_path / "cache"), _make_cache_entry())

        config = {"configurable": {"deps": _fake_deps(str(tmp_path / "cache")), "thread_id": "mapping-thread"}}
        command = asyncio.run(disease_harmonization_node(state, config))

        update = command.update
        steps = update["datasets"][ACCESSION]["steps"]
        assert steps["map_disease_labels_to_ontology"]["status"] == "completed"
        assert steps["review_disease_labels"]["status"] == "running"

        harmonization_dir = tmp_path / ACCESSION / "harmonization"
        assert (harmonization_dir / "guessed_disease_labels.json").exists()
        assert (harmonization_dir / "harmonized_disease_labels.json").exists()
        assert (harmonization_dir / "disease_label_candidates.json").exists()
        with open(harmonization_dir / "harmonized_disease_labels.json") as f:
            replayed = json.load(f)
        assert replayed["mappings"][0]["ontology_id"] == "MONDO:0007254"

    def test_flag_disabled_skips_cache(self, tmp_path):
        artifacts = _write_mapping_artifacts(str(tmp_path / ACCESSION))
        state = _make_mapping_state(str(tmp_path), artifacts)
        save_harmonization_decision_cache(str(tmp_path / "cache"), _make_cache_entry())

        config = {"configurable": {"deps": _fake_deps(str(tmp_path / "cache"), reuse=False), "thread_id": "flag-thread"}}
        # With reuse disabled the node would call the LLM, which raises in the fake deps.
        with pytest.raises(AssertionError, match="LLM was called"):
            asyncio.run(disease_harmonization_node(state, config))


class TestTryLoadDecisionCacheEntry:
    def test_returns_none_without_deps(self, tmp_path):
        artifacts = _write_mapping_artifacts(str(tmp_path / ACCESSION))
        state = _make_mapping_state(str(tmp_path), artifacts)
        config = {"configurable": {"thread_id": "no-deps"}}
        result = _try_load_decision_cache_entry(
            state,
            config,
            concept="disease",
            accession_code=ACCESSION,
            field_name=FIELD_NAME,
            source_labels=SOURCE_LABELS,
        )
        assert result is None

    def test_returns_entry_on_hit(self, tmp_path):
        artifacts = _write_mapping_artifacts(str(tmp_path / ACCESSION))
        state = _make_mapping_state(str(tmp_path), artifacts)
        save_harmonization_decision_cache(str(tmp_path / "cache"), _make_cache_entry())
        config = {"configurable": {"deps": _fake_deps(str(tmp_path / "cache")), "thread_id": "hit-thread"}}
        result = _try_load_decision_cache_entry(
            state,
            config,
            concept="disease",
            accession_code=ACCESSION,
            field_name=FIELD_NAME,
            source_labels=SOURCE_LABELS,
        )
        assert result is not None
        assert result.model == MODEL

    def test_flag_off_returns_none(self, tmp_path):
        artifacts = _write_mapping_artifacts(str(tmp_path / ACCESSION))
        state = _make_mapping_state(str(tmp_path), artifacts)
        save_harmonization_decision_cache(str(tmp_path / "cache"), _make_cache_entry())
        config = {"configurable": {"deps": _fake_deps(str(tmp_path / "cache"), reuse=False), "thread_id": "flag-off"}}
        result = _try_load_decision_cache_entry(
            state,
            config,
            concept="disease",
            accession_code=ACCESSION,
            field_name=FIELD_NAME,
            source_labels=SOURCE_LABELS,
        )
        assert result is None


class TestDecisionCacheSourceLabels:
    def test_disease_control_label_mirrors_tool_filtering(self):
        from methylcurate.agent.nodes.harmonize import _REVIEW_CONCEPT_CONFIGS

        assert _REVIEW_CONCEPT_CONFIGS["disease"]["column_name"] == "Disease_Status"
        sample_metadata = pd.DataFrame(
            {"Disease_Status": ["cancer", "Healthy", ""]},
        )
        protocol = {"disease_status": {"extraction": {"control_value": "healthy"}}}
        labels = _decision_cache_source_labels("disease", sample_metadata, protocol)
        # Mirrors _harmonize_ontology_labels: "Healthy" is filtered case-insensitively
        # and the protocol-cased control label is re-added as its own mapping source.
        assert labels == ["", "cancer", "healthy"]

    def test_disease_without_control_drops_empty_labels(self):
        sample_metadata = pd.DataFrame({"Disease_Status": ["cancer", ""]})
        protocol = {"disease_status": {"extraction": {"control_value": None}}}
        labels = _decision_cache_source_labels("disease", sample_metadata, protocol)
        assert labels == ["cancer"]

    def test_non_disease_concepts_use_raw_column_labels(self):
        sample_metadata = pd.DataFrame({"Sex": ["M", "F", "M"]})
        labels = _decision_cache_source_labels("sex", sample_metadata, None)
        assert labels == ["F", "M"]


def _write_review_artifacts(output_dir: str) -> list[ArtifactRef]:
    """Write the mapping + metadata artifacts the disease review node requires."""
    artifacts = _write_mapping_artifacts(output_dir)
    harmonization_dir = os.path.join(output_dir, "harmonization")
    guessed_path = os.path.join(harmonization_dir, "guessed_disease_labels.json")
    harmonized_path = os.path.join(harmonization_dir, "harmonized_disease_labels.json")
    candidates_path = os.path.join(harmonization_dir, "disease_label_candidates.json")
    entry = _make_cache_entry()
    entry_dump = entry.model_dump()
    with open(guessed_path, "w") as f:
        json.dump(entry_dump["guessed"], f)
    with open(harmonized_path, "w") as f:
        json.dump(entry_dump["selection"], f)
    with open(candidates_path, "w") as f:
        json.dump({"candidates": {k: [c.model_dump() for c in v] for k, v in entry.candidates.items()}}, f)
    return artifacts + [
        ArtifactRef.model_validate({"accession_code": ACCESSION, "path": guessed_path, "kind": "disease_label_guessing"}),
        ArtifactRef.model_validate({"accession_code": ACCESSION, "path": harmonized_path, "kind": "disease_label_harmonization"}),
        ArtifactRef.model_validate({"accession_code": ACCESSION, "path": candidates_path, "kind": "disease_label_candidates"}),
    ]


def _make_review_state(output_root: str, artifacts: list[ArtifactRef]) -> HarmonizationSubgraphState:
    dataset_dir = os.path.join(output_root, ACCESSION)
    dataset = HarmonizationDatasetState.model_validate({"accession": ACCESSION, "output_dir": dataset_dir})
    dataset.steps["map_disease_labels_to_ontology"].status = "completed"
    dataset.steps["review_disease_labels"].status = "running"
    return HarmonizationSubgraphState(
        run_id="test-run",
        config=HarmonizationIngestionConfig(
            output_root=output_root,
            accessions=[ACCESSION],
            artifacts=[a.model_dump() for a in artifacts],
        ),
        messages=[
            HumanMessage(
                id="user-2",
                content="harmonize GSE38608",
                additional_kwargs={"created_at": datetime.now(UTC).isoformat()},
            )
        ],
        datasets={ACCESSION: dataset},
    )


def _build_review_only_graph():
    from methylcurate.utils.helper import check_step_completion, get_accession_codes

    g = StateGraph(HarmonizationSubgraphState)
    g.add_node("disease_harmonization_review_node", disease_harmonization_review_node)

    def route_after_review(state: HarmonizationSubgraphState) -> str:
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


class TestReviewNodeCache:
    def test_prefills_decisions_from_cache_and_updates_after_submit(self, tmp_path):
        artifacts = _write_review_artifacts(str(tmp_path / ACCESSION))
        state = _make_review_state(str(tmp_path), artifacts)
        cache_root = str(tmp_path / "cache")
        save_harmonization_decision_cache(cache_root, _make_cache_entry())

        graph = _build_review_only_graph()
        cfg = {"configurable": {"deps": _fake_deps(cache_root), "thread_id": "review-cache-thread"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        payload = result["__interrupt__"][0].value["artifact"]
        assert "decisions" in payload
        assert len(payload["decisions"]) == 2
        assert "pre-filled" in payload["description"]

        submission = {
            "tool": {"name": "harmonizationReview", "tool_call_id": payload["id"]},
            "data": {
                "action": "submit",
                "decisions": [
                    {
                        "accession_code": ACCESSION,
                        "source_label": "breast cancer (tumor)",
                        "decision": "override",
                        "override_term": "breast carcinoma in situ",
                        "override_ontology_id": "MONDO:0021522",
                        "notes": "Corrected on re-review.",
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

        approved_path = tmp_path / ACCESSION / "harmonization" / "approved_disease_labels.json"
        assert approved_path.exists()
        with open(approved_path) as f:
            approved = json.load(f)
        assert approved["mappings"][0]["review_status"] == "overridden"
        assert approved["mappings"][0]["standardized_term"] == "breast carcinoma in situ"

        # The cache entry is rewritten with the latest decisions.
        updated = load_harmonization_decision_cache(
            cache_root,
            model=MODEL,
            provider=PROVIDER,
            accession_code=ACCESSION,
            concept="disease",
            field_name=FIELD_NAME,
            source_labels=SOURCE_LABELS,
        )
        assert updated is not None
        override_decision = next(d for d in updated.decisions if d.decision == "override")
        assert override_decision.override_term == "breast carcinoma in situ"
        assert updated.origin_run_id == "test-run"

    def test_no_prefill_without_cache(self, tmp_path):
        artifacts = _write_review_artifacts(str(tmp_path / ACCESSION))
        state = _make_review_state(str(tmp_path), artifacts)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"deps": _fake_deps(str(tmp_path / "cache")), "thread_id": "review-nocache-thread"}}

        result = asyncio.run(graph.ainvoke(state, cfg))
        assert "__interrupt__" in result
        payload = result["__interrupt__"][0].value["artifact"]
        assert "decisions" not in payload
        assert "pre-filled" not in payload["description"]


class TestEndToEndCacheRoundTrip:
    def test_review_then_rerun_replays_from_cache(self, tmp_path):
        """First run reviews and writes the cache; a rerun of the same data with
        the same model replays the mapping without calling the LLM."""
        artifacts = _write_review_artifacts(str(tmp_path / ACCESSION))
        cache_root = str(tmp_path / "cache")

        # First run: review with a fresh card, submit decisions, cache gets written.
        review_state = _make_review_state(str(tmp_path), artifacts)
        graph = _build_review_only_graph()
        cfg = {"configurable": {"deps": _fake_deps(cache_root), "thread_id": "e2e-review-thread"}}
        result = asyncio.run(graph.ainvoke(review_state, cfg))
        assert "__interrupt__" in result
        payload = result["__interrupt__"][0].value["artifact"]
        assert "decisions" not in payload
        submission = {
            "tool": {"name": "harmonizationReview", "tool_call_id": payload["id"]},
            "data": {
                "action": "submit",
                "decisions": [
                    {
                        "accession_code": ACCESSION,
                        "source_label": "breast cancer (tumor)",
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
        asyncio.run(graph.ainvoke(Command(resume=submission), cfg))

        # Second run: the mapping node replays from the cache without an LLM call.
        mapping_state = _make_mapping_state(str(tmp_path), artifacts)
        mapping_config = {"configurable": {"deps": _fake_deps(cache_root), "thread_id": "e2e-mapping-thread"}}
        command = asyncio.run(disease_harmonization_node(mapping_state, mapping_config))
        steps = command.update["datasets"][ACCESSION]["steps"]
        assert steps["map_disease_labels_to_ontology"]["status"] == "completed"
        assert steps["review_disease_labels"]["status"] == "running"


class TestLLMConfigFlag:
    def test_reuse_flag_defaults_on(self):
        config = LLMConfig(provider="ollama", model="m")
        assert config.reuse_harmonization_decisions is True

    def test_reuse_flag_can_be_disabled(self):
        config = LLMConfig(provider="ollama", model="m", reuse_harmonization_decisions=False)
        assert config.reuse_harmonization_decisions is False


class TestDefaultCacheRoot:
    def test_prefers_aais_cache_dir(self, monkeypatch):
        from methylcurate.tools.harmonize.decision_cache import DECISION_CACHE_DIR_NAME, _default_cache_root

        monkeypatch.setenv("AAIS_CACHE_DIR", "/custom/cache")
        monkeypatch.setenv("AAIS_OUTPUT_DIR", "/custom/outputs")
        assert _default_cache_root() == os.path.join("/custom/cache", DECISION_CACHE_DIR_NAME)

    def test_falls_back_to_aais_output_dir(self, monkeypatch):
        from methylcurate.tools.harmonize.decision_cache import DECISION_CACHE_DIR_NAME, _default_cache_root

        monkeypatch.delenv("AAIS_CACHE_DIR", raising=False)
        monkeypatch.setenv("AAIS_OUTPUT_DIR", "/custom/outputs")
        assert _default_cache_root() == os.path.join("/custom/outputs", DECISION_CACHE_DIR_NAME)

    def test_defaults_when_unconfigured(self, monkeypatch):
        from methylcurate.tools.harmonize.decision_cache import DECISION_CACHE_DIR_NAME, _default_cache_root

        monkeypatch.delenv("AAIS_CACHE_DIR", raising=False)
        monkeypatch.delenv("AAIS_OUTPUT_DIR", raising=False)
        assert _default_cache_root() == os.path.join("outputs", DECISION_CACHE_DIR_NAME)
