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
