import json
import os

import pandas as pd
import pytest
from langchain_core.messages import HumanMessage
from methylcurate.agent.nodes.benchmarking import (
    _get_harmonized_full_data_if_available,
    _get_harmonized_metadata,
    summarize_benchmarking_results,
)
from methylcurate.agent.state.models import (
    BenchmarkingDatasetState,
    BenchmarkingIngestionConfig,
    BenchmarkingSubgraphState,
)
from methylcurate.contracts.common import ArtifactRef
from methylcurate.utils.helper import compute_sha256
from scipy import stats


def _write_artifact(tmp_path, name, kind, writer, accession_code="GSE12345"):
    path = os.path.join(str(tmp_path), name)
    writer(path)
    return ArtifactRef.model_validate(
        {
            "accession_code": accession_code,
            "path": path,
            "kind": kind,
            "sha256": compute_sha256(path, is_path=True),
            "bytes": os.path.getsize(path),
            "created_at": "2026-12-07T00:00:00+00:00",
        }
    )


def _raw_metadata_df():
    return pd.DataFrame(
        {
            "Disease_Status": ["Case", "Control"],
            "Tissue": ["blood", "blood"],
            "Cell_Type": ["T cell", "T cell"],
            "Sex": ["Male", "Female"],
        },
        index=["GSM1", "GSM2"],
    )


class TestGetHarmonizedMetadata:
    def test_returns_empty_frame_without_artifacts(self):
        result = _get_harmonized_metadata("GSE12345", [])
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_reads_sex_harmonization_artifact(self, tmp_path):
        def _write_sex_json(path):
            with open(path, "w") as f:
                json.dump(
                    {
                        "mappings": [
                            {"source_label": "Female", "target_label": "Female"},
                            {"source_label": "Male", "target_label": "Male"},
                        ]
                    },
                    f,
                )

        artifact = _write_artifact(tmp_path, "sex_labels.json", "sex_label_harmonization", _write_sex_json)
        result = _get_harmonized_metadata("GSE12345", [artifact])
        assert not result.empty
        assert set(result.columns) == {"original_label", "harmonized_label", "harmonized_group_label"}
        assert sorted(result["original_label"]) == ["Female", "Male"]

    def test_falls_back_to_raw_merge(self):
        methylation_df = pd.DataFrame(
            {"cg0000002": [0.5, 0.6], "cg0000003": [0.1, 0.2]},
            index=["GSM1", "GSM2"],
        )
        metadata_df = _raw_metadata_df()
        merged, metadata_columns = _get_harmonized_full_data_if_available("GSE12345", metadata_df, methylation_df, [])
        assert merged.shape == (2, 6)
        assert set(merged.columns) == {"Disease_Status", "Tissue", "Cell_Type", "Sex", "cg0000002", "cg0000003"}
        assert metadata_columns == merged.columns.tolist()
        assert merged.loc["GSM2", "cg0000003"] == pytest.approx(0.2)

    def test_partial_harmonization_creates_female_column(self, tmp_path):
        def _write_sex_json(path):
            with open(path, "w") as f:
                json.dump(
                    {
                        "mappings": [
                            {"source_label": "Female", "target_label": "Female"},
                            {"source_label": "Male", "target_label": "Male"},
                        ]
                    },
                    f,
                )

        artifact = _write_artifact(tmp_path, "sex_labels.json", "sex_label_harmonization", _write_sex_json)
        methylation_df = pd.DataFrame(
            {"cg0000002": [0.5, 0.6]},
            index=["GSM1", "GSM2"],
        )
        metadata_df = _raw_metadata_df()
        merged, metadata_columns = _get_harmonized_full_data_if_available("GSE12345", metadata_df, methylation_df, [artifact])
        assert "female" in merged.columns
        assert merged["female"].tolist() == [0, 1]
        assert "female" in metadata_columns


def _make_predictions_df():
    return pd.DataFrame(
        {
            "Accession_Code": ["GSE12345"] * 4,
            "Disease_Status": ["Control", "Control", "Control", "Case"],
            "age": [50.0, 60.0, 70.0, 80.0],
            "horvath2013": [55.0, 58.0, 68.0, 10.0],
            "horvath2013_accel": [0.5, -1.0, 2.0, 9.0],
            "dunedinpace": [1.02, 0.98, 1.05, 1.30],
            "dunedinpace_accel": [1.02, 0.98, 1.05, 1.30],
        },
        index=["GSM1", "GSM2", "GSM3", "GSM4"],
    )


class TestSummarizeBenchmarkingResults:
    def test_summary_metrics_use_raw_predictions(self, tmp_path):
        analysis_dir = os.path.join(str(tmp_path), "analysis")
        os.makedirs(analysis_dir, exist_ok=True)

        def _write_predictions(path):
            _make_predictions_df().to_csv(path, index=True)

        def _write_protocol(path):
            with open(path, "w") as f:
                json.dump({"disease_status": {"extraction": {"control_value": "Control"}}}, f)

        artifacts = [
            _write_artifact(tmp_path, "predictions.csv", "dataset_benchmark", _write_predictions),
            _write_artifact(tmp_path, "extraction_protocol.json", "metadata_extraction_protocol", _write_protocol),
        ]

        dataset = BenchmarkingDatasetState(accession="GSE12345", output_dir=os.path.join(analysis_dir, "GSE12345"))
        dataset.steps["make_predictions"].status = "completed"
        state = BenchmarkingSubgraphState(
            run_id="test-run",
            config=BenchmarkingIngestionConfig(
                output_root=analysis_dir,
                accessions=["GSE12345"],
                clock_list=["horvath2013", "dunedinpace"],
                artifacts=artifacts,
            ),
            messages=[
                HumanMessage(
                    id="user-bench-1",
                    content="benchmark GSE12345",
                    additional_kwargs={"created_at": "2026-12-07T00:00:00+00:00"},
                )
            ],
            datasets={"GSE12345": dataset},
        )

        command = summarize_benchmarking_results(state, {"configurable": {"thread_id": "benchmark-summary-thread"}})
        update = command.update or {}
        summary_messages = [m for m in update["main_messages"] if getattr(m, "artifact", None) and "rows" in m.artifact]
        assert len(summary_messages) == 1
        rows = summary_messages[0].artifact["rows"]

        horvath_rows = [row for row in rows if row["clock"] == "horvath2013"]
        assert len(horvath_rows) == 2
        for row in horvath_rows:
            assert row["mae"] == pytest.approx(3.0)
            assert row["medae"] == pytest.approx(2.0)
            expected_r = stats.pearsonr([55.0, 58.0, 68.0], [50.0, 60.0, 70.0])[0]
            assert row["pearson_r"] == pytest.approx(expected_r)
        assert {row["accession_code"] for row in horvath_rows} == {"GSE12345", "Overall"}

        assert all(row["clock"] != "dunedinpace" for row in rows)
