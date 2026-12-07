import asyncio
import json
import os
from datetime import UTC, datetime

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command
from methylcurate.agent.graphs.harmonization import build_harmonization_graph
from methylcurate.agent.nodes.harmonize import harmonization_summary_node
from methylcurate.agent.state.models import (
    HarmonizationDatasetState,
    HarmonizationIngestionConfig,
    HarmonizationSubgraphState,
)
from methylcurate.contracts.common import ArtifactRef
from methylcurate.utils.helper import harmonization_summary_message

SUMMARY_ACCESSIONS = ["GSE100001", "GSE100002"]


def _write_approved_artifact(output_root: str, accession_code: str, concept: str, mappings: list[dict]) -> ArtifactRef:
    dataset_dir = os.path.join(output_root, accession_code)
    harmonization_dir = os.path.join(dataset_dir, "harmonization")
    os.makedirs(harmonization_dir, exist_ok=True)
    approved_path = os.path.join(harmonization_dir, f"approved_{concept}_labels.json")
    with open(approved_path, "w") as f:
        json.dump({"mappings": mappings}, f)
    return ArtifactRef.model_validate(
        {
            "accession_code": accession_code,
            "path": approved_path,
            "kind": f"{concept}_label_harmonization_approved",
        }
    )


def _make_summary_state(output_root: str, artifacts: list[ArtifactRef]) -> HarmonizationSubgraphState:
    datasets = {}
    for accession_code in SUMMARY_ACCESSIONS:
        dataset = HarmonizationDatasetState.model_validate({"accession": accession_code, "output_dir": os.path.join(output_root, accession_code)})
        dataset.steps["map_disease_labels_to_ontology"].status = "completed"
        dataset.steps["review_disease_labels"].status = "completed"
        dataset.steps["map_disease_group_labels"].status = "completed"
        dataset.steps["review_disease_group_labels"].status = "completed"
        dataset.steps["group_disease_labels"].status = "completed"
        dataset.steps["map_tissue_labels_to_ontology"].status = "completed"
        dataset.steps["review_tissue_labels"].status = "completed"
        dataset.steps["map_tissue_group_labels"].status = "completed"
        dataset.steps["review_tissue_group_labels"].status = "completed"
        dataset.steps["group_tissue_labels"].status = "completed"
        dataset.steps["harmonize_sex_labels"].status = "completed"
        dataset.steps["review_sex_labels"].status = "completed"
        if accession_code == "GSE100001":
            dataset.steps["map_cell_type_labels_to_ontology"].status = "completed"
            dataset.steps["review_cell_type_labels"].status = "completed"
        else:
            dataset.steps["map_cell_type_labels_to_ontology"].status = "canceled"
            dataset.steps["review_cell_type_labels"].status = "canceled"
        datasets[accession_code] = dataset
    return HarmonizationSubgraphState(
        run_id="summary-run",
        config=HarmonizationIngestionConfig(
            output_root=output_root,
            accessions=SUMMARY_ACCESSIONS,
            artifacts=[a.model_dump() for a in artifacts],
        ),
        messages=[
            HumanMessage(
                id="user-summary",
                content="harmonize datasets",
                additional_kwargs={"created_at": datetime.now(UTC).isoformat()},
            )
        ],
        datasets=datasets,
    )


def _write_group_approved_artifact(output_root: str, concept: str, mappings: list[dict]) -> ArtifactRef:
    harmonization_dir = os.path.join(output_root, "harmonization")
    os.makedirs(harmonization_dir, exist_ok=True)
    approved_path = os.path.join(harmonization_dir, f"approved_{concept}_group_labels.json")
    with open(approved_path, "w") as f:
        json.dump({"mappings": mappings}, f)
    return ArtifactRef.model_validate(
        {
            "path": approved_path,
            "kind": f"{concept}_group_label_harmonization_approved",
        }
    )


def _summary_state_with_artifacts(tmp_path):
    artifacts = [
        _write_approved_artifact(
            str(tmp_path),
            "GSE100001",
            "disease",
            [
                {"source_label": "cancer a", "standardized_term": "cancer", "review_status": "approved"},
                {"source_label": "cancer b", "standardized_term": "cancer", "review_status": "approved"},
                {"source_label": "control", "standardized_term": "Control", "review_status": "overridden"},
            ],
        ),
        _write_approved_artifact(
            str(tmp_path),
            "GSE100001",
            "sex",
            [
                {"source_label": "M", "standardized_term": "Male", "review_status": "approved"},
                {"source_label": "F", "standardized_term": "Female", "review_status": "approved"},
            ],
        ),
        _write_group_approved_artifact(
            str(tmp_path),
            "tissue",
            [
                {"source_label": "cortex", "standardized_term": "nervous system", "review_status": "approved"},
                {"source_label": "hippocampus", "standardized_term": "nervous system", "review_status": "approved"},
                {"source_label": "blood", "standardized_term": "blood", "review_status": "overridden"},
            ],
        ),
    ]
    return _make_summary_state(str(tmp_path), artifacts)


class TestHarmonizationSummaryMessage:
    def test_summary_content_and_deterministic_id(self, tmp_path):
        state = _summary_state_with_artifacts(tmp_path)
        message = harmonization_summary_message(state)
        assert isinstance(message, AIMessage)
        assert "Harmonization completed for 2 dataset(s)." in message.content
        # Grouped concepts label the two review levels explicitly.
        assert "Disease: 2 dataset(s) mapped, 2 reviewed" in message.content
        assert "labels: 2 approved, 1 overridden" in message.content
        assert "2 group-reviewed" in message.content
        assert "finalized metadata tables written for 2 dataset(s)" in message.content
        # The tissue group artifact (2 approved, 1 overridden) is counted.
        assert "groups: 2 approved, 1 overridden" in message.content
        assert "Cell type: 1 dataset(s) mapped, 1 reviewed" in message.content
        assert "1 skipped (metadata missing)" in message.content
        # Non-grouped concepts keep the plain mapping phrasing.
        assert "Sex: 2 dataset(s) mapped, 2 reviewed" in message.content
        assert "2 mapping(s) approved, 0 overridden" in message.content
        assert state.config.output_root in message.content

        again = harmonization_summary_message(state)
        assert again.id == message.id, "summary id must be deterministic so re-runs upsert"

    def test_summary_omits_group_counts_when_group_artifact_missing(self, tmp_path):
        state = _summary_state_with_artifacts(tmp_path)
        state.config.artifacts = [a for a in state.config.artifacts if a.kind != "tissue_group_label_harmonization_approved"]
        message = harmonization_summary_message(state)
        assert "group-reviewed" in message.content
        assert "groups:" not in message.content

    def test_summary_node_emits_message(self, tmp_path):
        state = _summary_state_with_artifacts(tmp_path)
        config = {"configurable": {"thread_id": "summary-thread"}}
        command = asyncio.run(harmonization_summary_node(state, config))
        assert isinstance(command, Command)
        message = command.update["messages"][0]
        assert isinstance(message, AIMessage)
        assert "Harmonization completed for 2 dataset(s)." in message.content
        assert command.update["main_messages"][0].id == message.id

    def test_summary_survives_unreadable_approved_artifact(self, tmp_path):
        state = _summary_state_with_artifacts(tmp_path)
        for artifact in state.config.artifacts:
            os.remove(artifact.path)
        message = harmonization_summary_message(state)
        assert "Harmonization completed for 2 dataset(s)." in message.content
        # Unreadable approved artifacts (granular and group) are skipped rather
        # than failing the summary; the approval-count clauses are omitted.
        assert "mapping(s) approved" not in message.content
        assert "labels:" not in message.content
        assert "groups:" not in message.content


class TestGraphWiring:
    def test_graph_contains_summary_node(self):
        g = build_harmonization_graph()
        assert "harmonization_summary_node" in g.nodes
        assert len(g.nodes) == 15

    def test_sex_review_routes_to_summary(self, tmp_path):
        from methylcurate.agent.graphs.harmonization import route_sex_harmonization_review_node

        state = _make_summary_state(str(tmp_path), [])
        assert route_sex_harmonization_review_node(state) == "harmonization_summary_node"
