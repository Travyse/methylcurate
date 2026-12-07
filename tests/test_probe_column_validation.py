import asyncio
import os
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from langchain_core.messages import HumanMessage
from methylcurate.agent.nodes.geo.data_extraction import (
    _pending_supplementary_file_artifacts,
    format_supplementary_data,
    merge_supplementary_file_data,
)
from methylcurate.agent.nodes.qc import quality_control_node
from methylcurate.agent.state.models import (
    DatasetQualityControlState,
    GeoDatasetState,
    GEOIngestionConfig,
    GeoIngestionSubgraphState,
    QualityControlIngestionConfig,
    QualityControlSubgraphState,
)
from methylcurate.contracts.common import ArtifactRef
from methylcurate.contracts.qc import InterarrayCorrelationQCInput
from methylcurate.utils.helper import (
    ProbeColumnValidationError,
    inspect_feather_columns,
    validate_methylation_probe_columns,
    write_feather,
)

CONFIG = {"configurable": {"thread_id": "test-thread"}}


def _human_message():
    return HumanMessage(
        id="user-validation-1",
        content="curate GSE12345",
        additional_kwargs={"created_at": datetime.now(UTC).isoformat()},
    )


def _cg_columns(n):
    return [f"cg{i:08d}" for i in range(n)]


def _value_columns(n):
    return [f"{0.1 + i * 1e-6:.15f}" for i in range(n)]


# ----------------------------
# Validator
# ----------------------------


class TestValidateMethylationProbeColumns:
    def test_accepts_cg_columns(self):
        validate_methylation_probe_columns(_cg_columns(150))

    def test_accepts_mixed_probe_prefixes(self):
        columns = [f"cg{i:08d}" for i in range(70)] + [f"ch{i:08d}" for i in range(50)] + [f"rs{i:08d}" for i in range(30)]
        validate_methylation_probe_columns(columns)

    def test_rejects_value_named_columns(self):
        with pytest.raises(ProbeColumnValidationError, match="do not look like Illumina probe IDs"):
            validate_methylation_probe_columns(_value_columns(150))

    def test_rejects_too_many_columns(self):
        with pytest.raises(ProbeColumnValidationError, match="exceeds the plausible maximum"):
            validate_methylation_probe_columns(_cg_columns(150), max_probes=100)

    def test_rejects_too_few_columns(self):
        with pytest.raises(ProbeColumnValidationError, match="at least"):
            validate_methylation_probe_columns(_cg_columns(50), min_probes=100)

    def test_error_lists_offending_examples(self):
        with pytest.raises(ProbeColumnValidationError) as excinfo:
            validate_methylation_probe_columns(_value_columns(150))
        assert "0.1" in str(excinfo.value)

    def test_is_probe_validation_error_subclass_of_value_error(self):
        assert issubclass(ProbeColumnValidationError, ValueError)


class TestInspectFeatherColumns:
    def test_returns_schema_names_without_loading(self, tmp_path):
        df = pd.DataFrame(np.random.default_rng(0).random((3, 150)).astype(np.float32), index=["s1", "s2", "s3"], columns=_cg_columns(150))
        path = str(tmp_path / "matrix.feather")
        write_feather(df, path)
        names = inspect_feather_columns(path)
        assert names[0] == "subject_id"
        assert names[1:4] == _cg_columns(3)
        assert len(names) == 151


# ----------------------------
# B1: format-time guard
# ----------------------------


class TestFinalizeFormattedArtifactRejectsBadColumns:
    def _return_dict(self):
        return {"config": {"artifacts": []}, "datasets": {"GSE12345": {"supplementary_data": {}}}}

    def _artifact(self, path):
        if not os.path.exists(path):
            with open(path, "w") as f:
                f.write("x")
        return ArtifactRef(accession_code="GSE12345", path=path, kind="supplementary_file_methylation_data", sha256="a" * 64, bytes=1)

    def test_rejects_value_named_columns(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _finalize_formatted_artifact

        df = pd.DataFrame(np.zeros((2, 150), dtype=np.float32), index=["s1", "s2"], columns=_value_columns(150))
        out_path = str(tmp_path / "bad_proc.feather")
        with pytest.raises(ProbeColumnValidationError):
            _finalize_formatted_artifact(df, out_path, self._return_dict(), "GSE12345", self._artifact(str(tmp_path / "raw.txt")), CONFIG)
        assert not os.path.exists(out_path)

    def test_accepts_probe_columns(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _finalize_formatted_artifact

        df = pd.DataFrame(np.zeros((2, 150), dtype=np.float32), index=["s1", "s2"], columns=_cg_columns(150))
        out_path = str(tmp_path / "good_proc.feather")
        return_dict = _finalize_formatted_artifact(df, out_path, self._return_dict(), "GSE12345", self._artifact(str(tmp_path / "raw.txt")), CONFIG)
        assert os.path.exists(out_path)
        assert return_dict["datasets"]["GSE12345"]["supplementary_data"]["a" * 64] == "running"


class TestFormatNodeMarksValidationFailure:
    def test_validation_failure_marks_file_failed(self, tmp_path, monkeypatch):
        raw_path = str(tmp_path / "raw.txt.gz")
        with open(raw_path, "w") as f:
            f.write("x")
        artifact = ArtifactRef(accession_code="GSE12345", path=raw_path, kind="supplementary_file_methylation_data", sha256="b" * 64, bytes=1)
        dataset = GeoDatasetState(accession="GSE12345", output_dir=str(tmp_path))
        dataset.steps["supplementary_file_check"].status = "running"
        state = GeoIngestionSubgraphState(
            run_id="test-run",
            config=GEOIngestionConfig(output_root=str(tmp_path), accessions=["GSE12345"], artifacts=[artifact.model_dump()]),
            messages=[_human_message()],
            datasets={"GSE12345": dataset},
        )

        async def _raise(*args, **kwargs):
            raise ProbeColumnValidationError("matrix columns do not look like Illumina probe IDs")

        monkeypatch.setattr("methylcurate.agent.nodes.geo.data_extraction.format_individual_methylation_data", _raise)

        cmd = asyncio.run(format_supplementary_data(state, CONFIG))
        assert cmd.update is not None
        update = cmd.update
        assert update["datasets"]["GSE12345"]["supplementary_data"]["b" * 64] == "failed"
        assert any("GSE12345" in e for e in update["errors"])

        # The failed file is no longer pending, so formatting is not retried.
        merged_state = state.model_copy(deep=True)
        if merged_state.datasets["GSE12345"].supplementary_data is None:
            merged_state.datasets["GSE12345"].supplementary_data = {}
        merged_state.datasets["GSE12345"].supplementary_data["b" * 64] = "failed"
        assert _pending_supplementary_file_artifacts(merged_state, "GSE12345") == []


class TestPendingSupplementaryFileArtifacts:
    def _state(self, tmp_path, *, formatted=False, failed=False):
        raw_path = str(tmp_path / "raw.txt.gz")
        if not os.path.exists(raw_path):
            with open(raw_path, "w") as f:
                f.write("x")
        raw = ArtifactRef(accession_code="GSE12345", path=raw_path, kind="supplementary_file_methylation_data", sha256="c" * 64, bytes=1)
        artifacts = [raw.model_dump()]
        if formatted:
            formatted_path = str(tmp_path / "raw.txt_proc.feather")
            if not os.path.exists(formatted_path):
                write_feather(
                    pd.DataFrame(np.zeros((1, 1), dtype=np.float32), index=["s1"], columns=["cg00000010"]),
                    formatted_path,
                )
            artifacts.append(
                ArtifactRef(
                    accession_code="GSE12345",
                    path=formatted_path,
                    kind="supplementary_file_methylation_data_formatted",
                    sha256="d" * 64,
                    bytes=1,
                ).model_dump()
            )
        dataset = GeoDatasetState(accession="GSE12345", output_dir=str(tmp_path))
        dataset.supplementary_data = {"c" * 64: "failed"} if failed else {}
        return GeoIngestionSubgraphState(
            run_id="test-run",
            config=GEOIngestionConfig(output_root=str(tmp_path), accessions=["GSE12345"], artifacts=artifacts),
            messages=[_human_message()],
            datasets={"GSE12345": dataset},
        )

    def test_unformatted_file_is_pending(self, tmp_path):
        assert len(_pending_supplementary_file_artifacts(self._state(tmp_path), "GSE12345")) == 1

    def test_formatted_file_is_not_pending(self, tmp_path):
        assert _pending_supplementary_file_artifacts(self._state(tmp_path, formatted=True), "GSE12345") == []

    def test_failed_file_is_not_pending(self, tmp_path):
        assert _pending_supplementary_file_artifacts(self._state(tmp_path, failed=True), "GSE12345") == []


# ----------------------------
# B2: merge-time guard
# ----------------------------


def _formatted_proc_artifact(tmp_path, name, columns, *, accession="GSE12345"):
    df = pd.DataFrame(np.random.default_rng(1).random((3, len(columns))).astype(np.float32), index=[f"s{i}" for i in range(3)], columns=columns)
    path = str(tmp_path / f"{name}_proc.feather")
    write_feather(df, path)
    return ArtifactRef(
        accession_code=accession, path=path, kind="supplementary_file_methylation_data_formatted", sha256=f"{name}" * 8, bytes=os.path.getsize(path)
    )


def _geo_state(tmp_path, artifacts, *, accession="GSE12345"):
    dataset = GeoDatasetState(accession=accession, output_dir=str(tmp_path))
    dataset.steps["supplementary_file_check"].status = "running"
    dataset.supplementary_data = {}
    return GeoIngestionSubgraphState(
        run_id="test-run",
        config=GEOIngestionConfig(output_root=str(tmp_path), accessions=[accession], artifacts=[a.model_dump() for a in artifacts]),
        messages=[_human_message()],
        datasets={accession: dataset},
    )


class TestMergeRejectsBadMatrix:
    def test_refuses_value_named_columns(self, tmp_path):
        artifacts = [
            _formatted_proc_artifact(tmp_path, "f1", _value_columns(150)),
            _formatted_proc_artifact(tmp_path, "f2", _value_columns(150)),
        ]
        state = _geo_state(tmp_path, artifacts)
        cmd = asyncio.run(merge_supplementary_file_data(state, CONFIG))
        assert cmd.update is not None
        update = cmd.update
        assert update["datasets"]["GSE12345"]["steps"]["supplementary_file_check"]["status"] == "failed"
        assert any("Refusing to write preqc_methylation_matrix" in e for e in update["errors"])
        assert not os.path.exists(os.path.join(str(tmp_path), "preqc_methylation_matrix.feather"))

    def test_merges_legit_probe_columns(self, tmp_path):
        artifacts = [
            _formatted_proc_artifact(tmp_path, "f1", _cg_columns(150)),
            _formatted_proc_artifact(tmp_path, "f2", _cg_columns(100) + [f"cg{i:08d}" for i in range(150, 180)]),
        ]
        state = _geo_state(tmp_path, artifacts)
        cmd = asyncio.run(merge_supplementary_file_data(state, CONFIG))
        assert cmd.update is not None
        update = cmd.update
        preqc_path = os.path.join(str(tmp_path), "preqc_methylation_matrix.feather")
        assert os.path.exists(preqc_path)
        assert update["datasets"]["GSE12345"]["steps"]["supplementary_file_check"]["status"] == "running"
        kinds = {a["kind"] if isinstance(a, dict) else a.kind for a in update["config"]["artifacts"]}
        assert "preqc_methylation_data" in kinds

    def test_single_file_link_rejects_stale_bad_matrix(self, tmp_path):
        artifacts = [_formatted_proc_artifact(tmp_path, "f1", _value_columns(150))]
        state = _geo_state(tmp_path, artifacts)
        cmd = asyncio.run(merge_supplementary_file_data(state, CONFIG))
        assert cmd.update is not None
        update = cmd.update
        assert update["datasets"]["GSE12345"]["steps"]["supplementary_file_check"]["status"] == "failed"
        assert not os.path.exists(os.path.join(str(tmp_path), "preqc_methylation_matrix.feather"))


# ----------------------------
# C: QC pre-flight guard
# ----------------------------


def _qc_state(tmp_path, artifact):
    dataset = DatasetQualityControlState(accession="GSE12345", output_dir=str(tmp_path))
    dataset.steps["review_quality_control"].status = "completed"
    dataset.steps["quality_control"].status = "running"
    return QualityControlSubgraphState(
        run_id="test-run",
        config=QualityControlIngestionConfig(output_root=str(tmp_path), accessions=["GSE12345"], artifacts=[artifact.model_dump()]),
        messages=[_human_message()],
        datasets={"GSE12345": dataset},
        interarray_correlation_qc_input=InterarrayCorrelationQCInput(correlation_cutoff=0.0),
    )


def _preqc_artifact(tmp_path, columns):
    rng = np.random.default_rng(2)
    mat = rng.uniform(0.97, 1.0, size=(4, len(columns))).astype(np.float32)
    df = pd.DataFrame(mat, index=[f"s{i}" for i in range(4)], columns=columns)
    path = str(tmp_path / "preqc_methylation_matrix.feather")
    write_feather(df, path)
    return ArtifactRef(accession_code="GSE12345", path=path, kind="preqc_methylation_data", sha256="e" * 64, bytes=os.path.getsize(path))


class TestQCPreFlight:
    def test_rejects_value_named_columns_without_loading(self, tmp_path):
        artifact = _preqc_artifact(tmp_path, _value_columns(150))
        state = _qc_state(tmp_path, artifact)
        cmd = quality_control_node(state, CONFIG)
        assert cmd.update is not None
        update = cmd.update
        assert update["datasets"]["GSE12345"]["steps"]["quality_control"]["status"] == "failed"
        assert any("Pre-QC matrix validation failed" in e for e in update["errors"])
        assert not os.path.exists(os.path.join(str(tmp_path), "GSE12345_processed_data.feather"))

    def test_accepts_legit_matrix_and_runs_qc(self, tmp_path):
        artifact = _preqc_artifact(tmp_path, _cg_columns(150))
        state = _qc_state(tmp_path, artifact)
        cmd = quality_control_node(state, CONFIG)
        assert cmd.update is not None
        update = cmd.update
        assert update["datasets"]["GSE12345"]["steps"]["quality_control"]["status"] == "completed"
        assert os.path.exists(os.path.join(str(tmp_path), "GSE12345_processed_data.feather"))
