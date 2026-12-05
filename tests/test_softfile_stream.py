import gzip
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SAMPLE_SOFT_CONTENT = "\n".join(
    [
        "^DATABASE = GeoMiame",
        "!Database_name = Gene Expression Omnibus (GEO)",
        "^SERIES = GSE12345",
        "!Series_title = Test Series",
        "!Series_summary = A synthetic methylation series",
        "!Series_overall_design = case/control study",
        "!Series_platform_id = GPL13534",
        "!Series_supplementary_file = ftp://ftp.ncbi.nlm.nih.gov/geo/series/GSE12nnn/GSE12345/suppl/GSE12345_extra.txt.gz",
        "^PLATFORM = GPL13534",
        "!Platform_title = Illumina HumanMethylation450 BeadChip",
        "#ID = ",
        "#NAME = ",
        "!platform_table_begin",
        "ID\tNAME",
        "cgA\tprobe_a",
        "cgB\tprobe_b",
        "!platform_table_end",
        "^SAMPLE = GSM111",
        "!Sample_title = control 1",
        "!Sample_characteristics_ch1 = tissue: brain",
        "!Sample_characteristics_ch1 = age: 55",
        "!Sample_supplementary_file = NONE",
        "!Sample_platform_id = GPL13534",
        "#ID_REF = ",
        "#VALUE = ",
        "#Detection Pval = ",
        "!sample_table_begin",
        "ID_REF\tVALUE\tDetection Pval",
        "cgA\t0.1\t0.01",
        "cgB\t0.5\t0.5",
        "cgC\t0.3\t0.02",
        "!sample_table_end",
        "^SAMPLE = GSM222",
        "!Sample_title = case 1",
        "!Sample_characteristics_ch1 = tissue: liver",
        "!Sample_supplementary_file = NONE",
        "#ID_REF = ",
        "#VALUE = ",
        "#Detection Pval = ",
        "!sample_table_begin",
        "ID_REF\tVALUE\tDetection Pval",
        "cgA\t0.7\t0.03",
        "cgD\t0.2\t0.04",
        "!sample_table_end",
    ]
)


@pytest.fixture
def soft_file(tmp_path: Path) -> str:
    path = tmp_path / "GSE12345_family.soft.gz"
    with gzip.open(path, "wt") as f:
        f.write(SAMPLE_SOFT_CONTENT + "\n")
    return str(path)


class TestParseSoftSeries:
    def test_series_metadata_matches_geoparse_shape(self, soft_file):
        from methylcurate.tools.geo.softfile_stream import parse_soft_series

        series = parse_soft_series(soft_file)

        assert series.name == "GSE12345"
        assert series.metadata["title"] == ["Test Series"]
        assert series.metadata["summary"] == ["A synthetic methylation series"]
        assert series.metadata["overall_design"] == ["case/control study"]
        assert series.metadata["platform_id"] == ["GPL13534"]
        assert series.metadata["supplementary_file"] == ["ftp://ftp.ncbi.nlm.nih.gov/geo/series/GSE12nnn/GSE12345/suppl/GSE12345_extra.txt.gz"]
        assert "Database_name" not in series.metadata

    def test_sample_metadata_repeated_keys_accumulate(self, soft_file):
        from methylcurate.tools.geo.softfile_stream import parse_soft_series

        series = parse_soft_series(soft_file)

        assert list(series.gsms.keys()) == ["GSM111", "GSM222"]
        assert series.gsms["GSM111"].metadata["title"] == ["control 1"]
        assert series.gsms["GSM111"].metadata["characteristics_ch1"] == ["tissue: brain", "age: 55"]
        assert series.gsms["GSM111"].metadata["supplementary_file"] == ["NONE"]
        assert series.gsms["GSM222"].metadata["title"] == ["case 1"]
        assert series.gsms["GSM222"].metadata["characteristics_ch1"] == ["tissue: liver"]

    def test_attribute_splitting_matches_geoparse(self):
        from methylcurate.tools.geo.softfile_stream import _split_attribute_line

        assert _split_attribute_line("!Sample_characteristics_ch1 = tissue: brain") == ("characteristics_ch1", "tissue: brain")
        assert _split_attribute_line("!Series_title = Test") == ("title", "Test")
        assert _split_attribute_line("!Sample_data_processing") == ("data_processing", "")


class TestExtractSoftMethylation:
    def test_filters_detection_and_aligns_probe_union(self, soft_file):
        from methylcurate.tools.geo.softfile_stream import extract_soft_methylation

        df = extract_soft_methylation(soft_file)

        assert list(df.index) == ["GSM111", "GSM222"]
        assert list(df.columns) == ["cgA", "cgC", "cgD"]
        assert df.index.name == "Sample"
        assert str(df.dtypes.iloc[0]) == "float32"
        assert df.loc["GSM111", "cgA"] == np.float32(0.1)
        assert df.loc["GSM111", "cgC"] == np.float32(0.3)
        assert np.isnan(df.loc["GSM111", "cgD"])
        assert df.loc["GSM222", "cgA"] == np.float32(0.7)
        assert df.loc["GSM222", "cgD"] == np.float32(0.2)
        assert np.isnan(df.loc["GSM222", "cgC"])

    def test_returns_empty_dataframe_when_no_sample_tables(self, tmp_path):
        from methylcurate.tools.geo.softfile_stream import extract_soft_methylation

        path = tmp_path / "GSE99999_family.soft.gz"
        with gzip.open(path, "wt") as f:
            f.write(
                "\n".join(
                    [
                        "^SERIES = GSE99999",
                        "!Series_title = No data",
                        "^SAMPLE = GSM1",
                        "!Sample_title = empty",
                    ]
                )
                + "\n"
            )

        df = extract_soft_methylation(str(path))
        assert isinstance(df, pd.DataFrame)
        assert df.empty

    def test_plain_soft_file_supported(self, tmp_path):
        from methylcurate.tools.geo.softfile_stream import extract_soft_methylation, parse_soft_series

        path = tmp_path / "GSE12345_family.soft"
        with open(path, "w") as f:
            f.write(SAMPLE_SOFT_CONTENT + "\n")

        series = parse_soft_series(str(path))
        assert series.name == "GSE12345"
        df = extract_soft_methylation(str(path))
        assert df.shape == (2, 3)


class TestParityWithGEOparse:
    def test_metadata_parity_with_geoparse(self, soft_file):
        import GEOparse
        from methylcurate.tools.geo.softfile_stream import parse_soft_series

        gse = GEOparse.get_GEO(filepath=soft_file, silent=True)
        series = parse_soft_series(soft_file)

        assert series.name == gse.name
        assert series.metadata == dict(gse.metadata)
        assert list(series.gsms.keys()) == list(gse.gsms.keys())
        for gsm_name, gsm in gse.gsms.items():
            assert series.gsms[gsm_name].metadata == dict(gsm.metadata)

    def test_methylation_parity_with_geoparse(self, soft_file):
        import GEOparse
        from methylcurate.tools.geo.extract_sample_level_metadata import _merge_to_dataframe
        from methylcurate.tools.geo.softfile_stream import extract_soft_methylation

        gse = GEOparse.get_GEO(filepath=soft_file, silent=True)

        methylation_rows = []
        methylation_col_names = []
        for gsm_name, gsm in gse.gsms.items():
            sample_data = gsm.table
            if sample_data is None or len(sample_data.columns.tolist()) < 1:
                continue
            detection_cols = [x for x in sample_data.columns if "detection" in x.lower()]
            if len(detection_cols) > 0:
                sample_data = sample_data[sample_data[detection_cols[0]] <= 0.05]
            if sample_data.empty or len(sample_data.columns.tolist()) < 1:
                continue
            methylation_rows.append([gsm_name] + sample_data["VALUE"].tolist())
            methylation_col_names.append(["Sample"] + sample_data["ID_REF"].tolist())

        expected = _merge_to_dataframe(methylation_rows, methylation_col_names, index_col="Sample").astype(np.float32)
        streamed = extract_soft_methylation(soft_file)

        pd.testing.assert_frame_equal(streamed, expected)


class TestDownloadFamilySoft:
    def _fake_response(self, chunks=("data",), content_length="4"):
        class FakeResponse:
            headers = {"Content-Length": content_length}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def raise_for_status(self):
                pass

            def iter_content(self, chunk_size):
                return iter([chunk.encode() for chunk in chunks])

        return FakeResponse()

    def test_builds_correct_url_and_writes_atomically(self, tmp_path, monkeypatch):
        from methylcurate.tools.geo import softfile_stream

        captured = {}

        def fake_get(url, stream=True, timeout=None):
            captured["url"] = url
            return self._fake_response()

        monkeypatch.setattr(softfile_stream.requests, "get", fake_get)
        path = softfile_stream.download_family_soft("GSE144858", str(tmp_path))

        assert captured["url"] == "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE144nnn/GSE144858/soft/GSE144858_family.soft.gz"
        assert path == str(tmp_path / "GSE144858_family.soft.gz")
        assert os.path.getsize(path) == 4
        assert not os.path.exists(path + ".part")

    def test_existing_file_skips_download(self, tmp_path, monkeypatch):
        from methylcurate.tools.geo import softfile_stream

        existing = tmp_path / "GSE144858_family.soft.gz"
        existing.write_bytes(b"cached")

        def fail_get(*args, **kwargs):
            raise AssertionError("download should not be attempted")

        monkeypatch.setattr(softfile_stream.requests, "get", fail_get)
        path = softfile_stream.download_family_soft("GSE144858", str(tmp_path))

        assert path == str(existing)

    def test_raises_after_retries_and_cleans_partial_file(self, tmp_path, monkeypatch):
        from methylcurate.tools.geo import softfile_stream

        monkeypatch.setattr(softfile_stream.time, "sleep", lambda seconds: None)

        def fake_get(*args, **kwargs):
            raise ConnectionError("network down")

        monkeypatch.setattr(softfile_stream.requests, "get", fake_get)

        with pytest.raises(RuntimeError, match="GSE12345"):
            softfile_stream.download_family_soft("GSE12345", str(tmp_path), max_retries=2)

        assert list(tmp_path.iterdir()) == []

    def test_rejects_non_gse_accession(self, tmp_path):
        from methylcurate.tools.geo import softfile_stream

        with pytest.raises(ValueError, match="GSE"):
            softfile_stream.download_family_soft("GSM123", str(tmp_path))
