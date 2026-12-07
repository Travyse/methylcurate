import gzip
import json
import re

import numpy as np
import pandas as pd
import pytest


def _write_supplementary_csv(path, *, mid_file_comment=False):
    header = "ID_REF\tsample 1 beta\tsample 1 det\tsample 2 beta\tsample 2 det\n"
    rows = [
        ("cg0001", "0.9", "0.01", "0.8", "0.5"),
        ("cg0002", "0.7", "0.02", "0.6", "0.03"),
        ("cg0003", "0.5", "0.9", "0.4", "0.01"),
        ("cg0004", "0.3", "0.04", "0.2", "0.06"),
    ]
    lines = ["# leading comment\n", header]
    if mid_file_comment:
        lines.append("#mid\tjunk\tvalues\there\tnow\n")
    lines.extend("\t".join(row) + "\n" for row in rows)
    with open(path, "w") as f:
        f.writelines(lines)


class TestStreamedDetectionFilter:
    beta_cols = ["sample 1 beta", "sample 2 beta"]
    det_cols = ["sample 1 det", "sample 2 det"]
    det_pat = re.compile(r"^sample \d+ det$", re.IGNORECASE)

    def test_preserves_probe_ids_and_filters_detection_pvalues(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _run_streamed_chunked_detection_filter

        path = str(tmp_path / "supp.txt")
        _write_supplementary_csv(path)
        df = _run_streamed_chunked_detection_filter(path, "\t", "ID_REF", self.beta_cols, self.det_cols, self.det_pat)

        assert list(df.index) == self.beta_cols
        assert list(df.columns) == ["cg0001", "cg0002", "cg0003", "cg0004"]
        assert df.dtypes.eq(np.float32).all()
        assert df.loc["sample 1 beta", "cg0001"] == pytest.approx(0.9)
        assert df.loc["sample 2 beta", "cg0002"] == pytest.approx(0.6)
        # detection p-value >= 0.05 masks the beta value
        assert np.isnan(df.loc["sample 2 beta", "cg0001"])
        assert np.isnan(df.loc["sample 1 beta", "cg0003"])

    def test_pandas_fallback_on_pyarrow_unsupported_file(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _run_streamed_chunked_detection_filter

        path = str(tmp_path / "supp_comments.txt")
        _write_supplementary_csv(path, mid_file_comment=True)
        df = _run_streamed_chunked_detection_filter(path, "\t", "ID_REF", self.beta_cols, self.det_cols, self.det_pat)

        assert list(df.columns) == ["cg0001", "cg0002", "cg0003", "cg0004"]
        assert df.loc["sample 1 beta", "cg0001"] == pytest.approx(0.9)
        assert np.isnan(df.loc["sample 2 beta", "cg0001"])

    def test_autodetects_probe_index_when_index_col_name_is_none(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _run_streamed_chunked_detection_filter

        path = str(tmp_path / "supp.txt")
        _write_supplementary_csv(path)
        df = _run_streamed_chunked_detection_filter(path, "\t", None, self.beta_cols, self.det_cols, self.det_pat)

        assert list(df.columns) == ["cg0001", "cg0002", "cg0003", "cg0004"]
        assert df.loc["sample 1 beta", "cg0002"] == pytest.approx(0.7)

    def test_no_detection_pattern_keeps_all_beta_values(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _run_streamed_chunked_detection_filter

        path = str(tmp_path / "supp.txt")
        _write_supplementary_csv(path)
        df = _run_streamed_chunked_detection_filter(path, "\t", "ID_REF", self.beta_cols, self.det_cols, None)

        assert list(df.columns) == ["cg0001", "cg0002", "cg0003", "cg0004"]
        assert df.loc["sample 2 beta", "cg0001"] == pytest.approx(0.8)
        assert df.loc["sample 1 beta", "cg0003"] == pytest.approx(0.5)


class TestHeaderInfo:
    def test_counts_leading_comments(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _header_info

        path = tmp_path / "plain.txt"
        path.write_text("# c1\n# c2\n\nA\tB\n1\t2\n")
        n_skip, cols = _header_info(str(path), "\t")
        assert n_skip == 3
        assert cols == ["A", "B"]

    def test_reads_gzip_headers(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _header_info

        path = tmp_path / "gz.csv.gz"
        with gzip.open(path, "wt") as f:
            f.write("# c\nA,B\n1,2\n")
        n_skip, cols = _header_info(str(path), ",")
        assert n_skip == 1
        assert cols == ["A", "B"]


class TestWriteFeatherRoundTrip:
    def test_wide_float32_matrix_round_trip(self, tmp_path):
        from methylcurate.utils.helper import read_feather, write_feather

        rng = np.random.default_rng(0)
        mat = rng.random((5, 60)).astype(np.float32)
        mat[0, 0] = np.nan
        df = pd.DataFrame(
            mat,
            index=[f"sample {i}" for i in range(5)],
            columns=[f"cg{i:05d}" for i in range(60)],
        )
        path = str(tmp_path / "wide.feather")
        write_feather(df, path)
        rt = read_feather(path)

        assert list(rt.index) == list(df.index)
        assert list(rt.columns) == list(df.columns)
        assert rt.dtypes.eq(np.float32).all()
        assert np.allclose(rt.to_numpy(), df.to_numpy(), equal_nan=True)

    def test_mixed_dtypes_fall_back_to_pandas_conversion(self, tmp_path):
        from methylcurate.utils.helper import read_feather, write_feather

        df = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]}, index=["s1", "s2"])
        path = str(tmp_path / "mixed.feather")
        write_feather(df, path)
        rt = read_feather(path)

        assert list(rt.index) == ["s1", "s2"]
        assert list(rt.columns) == ["a", "b"]
        assert list(rt["b"]) == ["x", "y"]
        assert list(rt["a"]) == [1.0, 2.0]


class TestPatternHealth:
    def test_counts_matches_overlap_and_unexplained_rate(self):
        from methylcurate.tools.geo.extract_supplementary_data import _pattern_health

        cols = ["sample 1 beta", "sample 1 det", "sample 2 beta", "sample 2 det", "annotation"]
        health = _pattern_health(r"^sample \d+ beta$", r"^sample \d+ det$", cols)
        assert health["beta_matched"] == {"sample 1 beta", "sample 2 beta"}
        assert health["det_matched"] == {"sample 1 det", "sample 2 det"}
        assert health["overlap"] == set()
        assert health["unexplained"] == ["annotation"]
        assert health["unexplained_rate"] == pytest.approx(0.2)

    def test_detects_pattern_overlap(self):
        from methylcurate.tools.geo.extract_supplementary_data import _pattern_health

        cols = ["x_beta", "x_det", "other"]
        health = _pattern_health(r"^x_", r"_det$", cols)
        assert "x_det" in health["overlap"]
        assert health["unexplained"] == ["other"]

    def test_missing_detection_pattern_explains_nothing_extra(self):
        from methylcurate.tools.geo.extract_supplementary_data import _pattern_health

        cols = ["c1", "c2"]
        health = _pattern_health(r"^c\d$", None, cols)
        assert health["beta_matched"] == {"c1", "c2"}
        assert health["det_matched"] == set()
        assert health["unexplained"] == []
        assert health["unexplained_rate"] == 0.0

    def test_empty_columns(self):
        from methylcurate.tools.geo.extract_supplementary_data import _pattern_health

        health = _pattern_health(r"^x$", r"^y$", [])
        assert health["unexplained_rate"] == 0.0
        assert health["unexplained"] == []


class TestGenerateDataSamples:
    def test_reproducible_with_same_seed(self):
        from methylcurate.tools.geo.extract_supplementary_data import _generate_data_samples

        df = pd.DataFrame(np.arange(40).reshape(4, 10), columns=[f"col{i}" for i in range(10)])
        md1, s1 = _generate_data_samples(df, seed=3)
        md2, s2 = _generate_data_samples(df, seed=3)
        assert md1 == md2
        assert list(s1.columns) == list(s2.columns)

    def test_different_seeds_differ(self):
        from methylcurate.tools.geo.extract_supplementary_data import _generate_data_samples

        df = pd.DataFrame(np.arange(40).reshape(4, 10), columns=[f"col{i}" for i in range(10)])
        md1, s1 = _generate_data_samples(df, seed=0)
        md2, s2 = _generate_data_samples(df, seed=1)
        assert list(s1.columns) != list(s2.columns) or md1 != md2


def _resolved_scheme_payload():
    return {
        "beta_column": {
            "status": "resolved",
            "pattern": "^x beta$",
            "column_evidence": ["x beta"],
            "evidence": ["Values bound between 0 and 1."],
        },
        "detection_column": {
            "status": "resolved",
            "pattern": "^x det$",
            "column_evidence": ["x det"],
            "evidence": ["Values consistent with detection p-values."],
        },
    }


class TestLoadCachedColumnScheme:
    def test_reuses_matching_model_and_artifact(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _load_cached_column_scheme

        path = tmp_path / "scheme.json"
        payload = {"_meta": {"model": "m1", "provider": "ollama", "artifact_sha256": "abc"}, **_resolved_scheme_payload()}
        path.write_text(json.dumps(payload))

        scheme = _load_cached_column_scheme(str(path), "m1", "ollama", "abc")
        assert scheme is not None
        assert scheme.beta_column.pattern == "^x beta$"
        assert scheme.detection_column.status == "resolved"

    def test_rejects_model_provider_or_artifact_mismatch(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _load_cached_column_scheme

        path = tmp_path / "scheme.json"
        payload = {"_meta": {"model": "m1", "provider": "ollama", "artifact_sha256": "abc"}, **_resolved_scheme_payload()}
        path.write_text(json.dumps(payload))

        assert _load_cached_column_scheme(str(path), "other-model", "ollama", "abc") is None
        assert _load_cached_column_scheme(str(path), "m1", "openai", "abc") is None
        assert _load_cached_column_scheme(str(path), "m1", "ollama", "changed-sha") is None

    def test_rejects_legacy_json_without_meta(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _load_cached_column_scheme

        path = tmp_path / "legacy.json"
        path.write_text(json.dumps(_resolved_scheme_payload()))
        assert _load_cached_column_scheme(str(path), "m1", "ollama", "abc") is None

    def test_rejects_missing_or_malformed_files(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _load_cached_column_scheme

        assert _load_cached_column_scheme(str(tmp_path / "nope.json"), "m1", "ollama", "abc") is None
        bad = tmp_path / "bad.json"
        bad.write_text("{not json")
        assert _load_cached_column_scheme(str(bad), "m1", "ollama", "abc") is None

    def test_rejects_unresolved_beta_status(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _load_cached_column_scheme

        path = tmp_path / "unresolved.json"
        payload = {
            "_meta": {"model": "m1", "provider": "ollama", "artifact_sha256": "abc"},
            **_resolved_scheme_payload(),
        }
        payload["beta_column"]["status"] = "missing"
        path.write_text(json.dumps(payload))
        assert _load_cached_column_scheme(str(path), "m1", "ollama", "abc") is None


class TestLLMConfigReuseFlag:
    def test_reuse_flag_defaults_off(self):
        from methylcurate.agent.llm.client import LLMConfig

        cfg = LLMConfig(provider="ollama", model="test-model")
        assert cfg.reuse_column_schemes is False

    def test_reuse_flag_can_be_enabled(self):
        from methylcurate.agent.llm.client import LLMConfig

        cfg = LLMConfig(provider="ollama", model="test-model", reuse_column_schemes=True)
        assert cfg.reuse_column_schemes is True


def _write_short_header_csv(path, *, n_probes=4, n_samples=2):
    """Write a supplementary file whose header lacks the probe-ID column name.

    Mirrors GSE134379's layout: the header names only the interleaved
    beta/detection sample columns (one fewer field than each data row), so
    the probe IDs in data field 1 have no header entry.
    """
    header_fields = []
    for s in range(1, n_samples + 1):
        header_fields.append(f"Beta value for S{s:02d}--{s:02d}")
        header_fields.append("Detection P Value")
    lines = ["\t".join(header_fields) + "\n"]
    for p in range(n_probes):
        fields = [f"cg{p:04d}"]
        for s in range(1, n_samples + 1):
            beta = f"{0.5 + 0.01 * ((p + s) % 10):.2f}"
            det = "0.01" if (p + s) % 3 else "0.9"
            fields.extend([beta, det])
        lines.append("\t".join(fields) + "\n")
    with open(path, "w") as f:
        f.writelines(lines)


class TestDetectShortHeader:
    def test_true_when_header_missing_probe_id_name(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _detect_short_header

        path = str(tmp_path / "short.txt")
        _write_short_header_csv(path)
        with open(path) as f:
            first_line = f.readline()
        assert _detect_short_header(open, path, "\t", first_line) is True

    def test_false_for_well_formed_file(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _detect_short_header

        path = str(tmp_path / "well.txt")
        _write_supplementary_csv(path)
        with open(path) as f:
            f.readline()  # skip leading comment
            first_line = f.readline()
        assert _detect_short_header(open, path, "\t", first_line) is False

    def test_false_when_first_data_field_not_probe_like(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _detect_short_header

        path = str(tmp_path / "not_probe.txt")
        with open(path, "w") as f:
            f.write("A\tB\nnot-a-probe\t1\t2\n")
        assert _detect_short_header(open, path, "\t", "A\tB\n") is False

    def test_false_when_first_header_field_is_empty(self, tmp_path):
        """Files with an unnamed (empty) first header field are well formed.

        The header field count must include the empty leading field, so a
        leading delimiter must not be stripped when counting (regression
        for GSE122244-style layouts).
        """
        from methylcurate.tools.geo.extract_supplementary_data import _detect_short_header

        path = str(tmp_path / "empty_first_name.txt")
        with open(path, "w") as f:
            f.write("\tSample1\tSample2\ncg0001\t0.1\t0.2\ncg0002\t0.3\t0.4\n")
        assert _detect_short_header(open, path, "\t", "\tSample1\tSample2\n") is False

    def test_light_read_regression_empty_first_header_field(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _read_sample_data_light

        path = str(tmp_path / "empty_first_name.txt")
        with open(path, "w") as f:
            f.write("\tSample1\tSample2\ncg0001\t0.1\t0.2\ncg0002\t0.3\t0.4\n")
        sample_data, _, index_col_name = _read_sample_data_light(path)
        assert index_col_name == "Unnamed: 0"
        assert list(sample_data.index) == ["cg0001", "cg0002"]

    def test_false_for_header_only_file(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _detect_short_header

        path = str(tmp_path / "only_header.txt")
        with open(path, "w") as f:
            f.write("A\tB\n")
        assert _detect_short_header(open, path, "\t", "A\tB\n") is False


class TestShortHeaderReads:
    def test_light_read_aligns_columns_and_returns_none_index_name(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _read_sample_data_light

        path = str(tmp_path / "short.txt")
        _write_short_header_csv(path)
        sample_data, delimiter, index_col_name = _read_sample_data_light(path)

        assert delimiter == "\t"
        assert index_col_name is None
        # Probe IDs are the index; all beta/detection columns survive.
        assert list(sample_data.index[:4]) == ["cg0000", "cg0001", "cg0002", "cg0003"]
        beta_named = [c for c in sample_data.columns if c.startswith("beta value for s")]
        det_named = [c for c in sample_data.columns if c.startswith("detection p value")]
        assert len(beta_named) == 2
        assert len(det_named) == 2
        # Option-2 alignment: beta values land under the beta headers.
        assert sample_data["beta value for s01--01"].iloc[0] == pytest.approx(0.51)

    def test_full_read_aligns_short_header_file(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _read_sample_data

        path = str(tmp_path / "short.txt")
        _write_short_header_csv(path)
        sample_data = _read_sample_data(path)

        assert list(sample_data.index[:4]) == ["cg0000", "cg0001", "cg0002", "cg0003"]
        assert len(sample_data.columns) == 4
        assert sample_data["beta value for s02--02"].iloc[1] == pytest.approx(0.53)

    def test_light_read_regression_well_formed_file(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _read_sample_data_light

        path = str(tmp_path / "well.txt")
        _write_supplementary_csv(path)
        sample_data, delimiter, index_col_name = _read_sample_data_light(path)
        assert index_col_name == "ID_REF"
        assert list(sample_data.index[:4]) == ["cg0001", "cg0002", "cg0003", "cg0004"]


class TestShortHeaderStreamedFilter:
    beta_cols = ["beta value for s01--01", "beta value for s02--02"]
    det_cols = ["detection p value", "detection p value.1"]
    det_pat = re.compile(r"^detection p value(\.\d+)?$", re.IGNORECASE)

    def test_formats_short_header_file_with_probe_ids_and_all_samples(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _run_streamed_chunked_detection_filter

        path = str(tmp_path / "short.txt")
        _write_short_header_csv(path, n_probes=4, n_samples=2)
        df = _run_streamed_chunked_detection_filter(path, "\t", None, self.beta_cols, self.det_cols, None)

        # pyarrow rejects the ragged rows, so the pandas fallback runs; its
        # auto-index must be preserved so probe IDs become the columns.
        assert list(df.index) == self.beta_cols
        assert list(df.columns) == ["cg0000", "cg0001", "cg0002", "cg0003"]
        # All samples retained, beta values aligned with their headers.
        assert df.loc["beta value for s01--01", "cg0000"] == pytest.approx(0.51)
        assert df.loc["beta value for s02--02", "cg0000"] == pytest.approx(0.52)

    def test_detection_filtering_on_short_header_file(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _run_streamed_chunked_detection_filter

        path = str(tmp_path / "short.txt")
        _write_short_header_csv(path, n_probes=4, n_samples=2)
        df = _run_streamed_chunked_detection_filter(path, "\t", None, self.beta_cols, self.det_cols, self.det_pat)

        assert list(df.columns) == ["cg0000", "cg0001", "cg0002", "cg0003"]
        # cg0000/s01: det 0.01 (< 0.05) -> beta kept
        assert df.loc["beta value for s01--01", "cg0000"] == pytest.approx(0.51)
        # cg0001/s02: det 0.9 (>= 0.05) -> beta masked
        assert np.isnan(df.loc["beta value for s02--02", "cg0001"])
        # cg0000/s02: det 0.01 (< 0.05) -> beta kept
        assert df.loc["beta value for s02--02", "cg0000"] == pytest.approx(0.52)


class TestIndexIsProbeLike:
    def test_probe_id_index_is_probe_like(self):
        from methylcurate.tools.geo.extract_supplementary_data import _index_is_probe_like

        index = pd.Index([f"cg{i:04d}" for i in range(100)])
        assert _index_is_probe_like(index) is True

    def test_range_index_is_not_probe_like(self):
        from methylcurate.tools.geo.extract_supplementary_data import _index_is_probe_like

        assert _index_is_probe_like(pd.RangeIndex(0, 100)) is False

    def test_value_index_is_not_probe_like(self):
        from methylcurate.tools.geo.extract_supplementary_data import _index_is_probe_like

        index = pd.Index([f"{0.1 + i * 1e-6:.6f}" for i in range(100)])
        assert _index_is_probe_like(index) is False


class TestConsumeAlignmentSafetyNet:
    def test_raises_clear_error_when_id_column_missing_and_index_not_probe_like(self, tmp_path):
        from methylcurate.tools.geo.extract_supplementary_data import _run_streamed_chunked_detection_filter

        path = str(tmp_path / "well.txt")
        _write_supplementary_csv(path)
        with pytest.raises(ValueError, match="Probe-ID column"):
            _run_streamed_chunked_detection_filter(
                path, "\t", "no_such_column", ["sample 1 beta", "sample 2 beta"], ["sample 1 det", "sample 2 det"], None
            )
