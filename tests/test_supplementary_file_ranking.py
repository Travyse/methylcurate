import gzip
import os
from unittest.mock import patch

import pytest
from methylcurate.contracts.geo import (
    CATEGORY_LABELS,
    SupplementaryFileRank,
    SupplementaryFileRanking,
    build_ranked_supplementary_file_options,
    describe_supplementary_file_rank,
)
from methylcurate.tools.geo.supplementary_file_ranking import (
    BASE_SCORES,
    SniffError,
    _classify_and_score,
    _decompress_gzip_prefix,
    _extension_of,
    _fetch_prefix,
    _file_size,
    _is_sniffable,
    _sniff_text,
    _to_text,
    rank_supplementary_files,
)

BETA_PREFIX = "ID_REF\tSample_1\tSample_2\tSample_3\n" + "".join(f"cg{i:08d}\t0.{i % 10}1\t0.{i % 10}4\t0.{i % 10}7\n" for i in range(1, 40))
MVAL_PREFIX = "ID_REF\tSample_1\tSample_2\n" + "".join(f"cg{i:08d}\t-{i + 1}.{i % 10}\t{i % 3}.{i % 10}\n" for i in range(1, 40))
SIGNAL_PREFIX = "ID_REF\tMethylated_Signal\tUnmethylated_Signal\n" + "".join(f"cg{i:08d}\t{i * 3121}\t{i * 977}\n" for i in range(1, 40))


class TestExtensionDetection:
    def test_delimited_variants_are_sniffable(self):
        for name in ("file.csv", "file.txt", "file.tsv", "file.csv.gz", "file.txt.gz", "file.tsv.gz"):
            assert _is_sniffable(f"https://x/{name}")

    def test_two_part_gz_extension_is_recognized(self):
        assert _extension_of("https://x/data.txt.gz") == ".txt.gz"

    def test_archive_extensions_are_not_sniffable(self):
        for name in ("data_RAW.tar", "data_RAW.tar.gz", "data.tgz", "data.zip", "data.7z"):
            assert not _is_sniffable(f"https://x/{name}")

    def test_xlsx_and_idat_are_not_sniffable(self):
        assert not _is_sniffable("https://x/data.xlsx")
        assert not _is_sniffable("https://x/data.idat")

    def test_tar_gz_is_an_archive_not_a_text_gz(self):
        assert _extension_of("https://x/data_RAW.tar.gz") == ".tar.gz"


class TestSniff:
    def test_beta_prefix_is_probe_like_with_unit_values(self):
        sniff = _sniff_text(BETA_PREFIX)
        assert sniff.probe_like_fraction >= 0.8
        assert sniff.frac_in_unit_interval >= 0.95
        assert sniff.frac_negative == 0.0
        assert sniff.signal_header is False

    def test_mval_prefix_has_negative_values(self):
        sniff = _sniff_text(MVAL_PREFIX)
        assert sniff.probe_like_fraction >= 0.8
        assert sniff.frac_negative > 0.0
        assert sniff.frac_large == 0.0

    def test_signal_header_is_detected(self):
        sniff = _sniff_text(SIGNAL_PREFIX)
        assert sniff.signal_header is True

    def test_signal_values_are_large_and_positive(self):
        sniff = _sniff_text("ID_REF\tcol1\tcol2\n" + "".join(f"row{i}\t{i * 5000}\t{i * 3000}\n" for i in range(1, 40)))
        assert sniff.frac_large > 0.5
        assert sniff.frac_negative == 0.0

    def test_probes_as_columns_layout_is_detected(self):
        text = "Sample\tcg00000001\tcg00000002\tcg00000003\tcg00000004\nS1\t0.5\t0.6\t0.7\t0.2\nS2\t0.1\t0.2\t0.3\t0.4\n"
        sniff = _sniff_text(text)
        assert sniff.probe_like_header_fraction >= 0.8

    def test_comment_lines_are_skipped_before_header(self):
        text = "# platform metadata\n# another comment\n" + BETA_PREFIX
        sniff = _sniff_text(text)
        assert sniff.header_columns[0] == "id_ref"

    def test_no_delimiter_raises_sniff_error(self):
        with pytest.raises(SniffError):
            _sniff_text("justonelongtokenwithnodelimiter\nalsobroken\n")

    def test_missing_header_raises_sniff_error(self):
        with pytest.raises(SniffError):
            _sniff_text("# only comments\n# no header\n")


class TestGzipPrefix:
    def test_gzip_prefix_round_trips(self):
        raw = BETA_PREFIX.encode("utf-8")
        compressed = gzip.compress(raw)
        out = _decompress_gzip_prefix(compressed)
        assert out.decode("utf-8").startswith("ID_REF")

    def test_decompressed_output_is_bounded(self):
        raw = (BETA_PREFIX * 100).encode("utf-8")
        out = _decompress_gzip_prefix(gzip.compress(raw), max_out=1024)
        assert len(out) <= 1024

    def test_to_text_handles_gzip_named_url(self):
        text = _to_text(gzip.compress(BETA_PREFIX.encode("utf-8")), "https://x/data.txt.gz")
        assert text is not None and text.startswith("ID_REF")

    def test_to_text_handles_plain_url(self):
        text = _to_text(BETA_PREFIX.encode("utf-8"), "https://x/data.txt")
        assert text is not None and text.startswith("ID_REF")

    def test_to_text_falls_back_when_gz_named_file_is_plain(self):
        text = _to_text(BETA_PREFIX.encode("utf-8"), "https://x/data.txt.gz")
        assert text is not None and text.startswith("ID_REF")


def _mock_response(status=200, headers=None, content=b""):
    class _Response:
        def __init__(self, status, headers, content):
            self.status_code = status
            self.headers = headers or {}
            self._content = content

        def iter_content(self, chunk_size=None):
            yield self._content

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    return _Response(status, headers, content)


class TestFetchHelpers:
    def test_file_size_uses_content_length(self):
        with patch("methylcurate.tools.geo.supplementary_file_ranking.requests.head") as mock_head:
            mock_head.return_value = _mock_response(headers={"Content-Length": "12345"})
            assert _file_size("https://x/data.txt") == 12345

    def test_file_size_returns_none_on_error(self):
        import requests as requests_module

        with patch("methylcurate.tools.geo.supplementary_file_ranking.requests.head") as mock_head:
            mock_head.side_effect = requests_module.RequestException("boom")
            assert _file_size("https://x/data.txt") is None

    def test_fetch_prefix_truncates_to_requested_bytes(self):
        with patch("methylcurate.tools.geo.supplementary_file_ranking.requests.get") as mock_get:
            mock_get.return_value = _mock_response(content=b"x" * 200_000)
            raw = _fetch_prefix("https://x/data.txt", 65536)
            assert raw is not None
            assert len(raw) == 65536

    def test_fetch_prefix_returns_none_on_error(self):
        import requests as requests_module

        with patch("methylcurate.tools.geo.supplementary_file_ranking.requests.get") as mock_get:
            mock_get.side_effect = requests_module.RequestException("boom")
            assert _fetch_prefix("https://x/data.txt", 65536) is None


class TestClassifyAndScore:
    URL_BETA = "https://x/GSE12345_beta_values.txt"
    URL_SIGNAL = "https://x/GSE12345_signal_intensities.txt"
    URL_MVAL = "https://x/GSE12345_m_values.txt"

    def test_beta_matrix_ranks_first(self):
        rank = _classify_and_score(self.URL_BETA, 250_000_000, _sniff_text(BETA_PREFIX), True)
        assert rank.category == "beta_like"
        assert rank.score >= BASE_SCORES["beta_like"]
        assert rank.sniffed is True

    def test_signal_intensities_rank_last(self):
        rank = _classify_and_score(self.URL_SIGNAL, 900_000_000, _sniff_text(SIGNAL_PREFIX), True)
        assert rank.category == "signal_intensities"
        assert rank.score <= BASE_SCORES["signal_intensities"]

    def test_m_value_ranks_below_beta(self):
        beta_rank = _classify_and_score(self.URL_BETA, 250_000_000, _sniff_text(BETA_PREFIX), True)
        mval_rank = _classify_and_score(self.URL_MVAL, 250_000_000, _sniff_text(MVAL_PREFIX), True)
        assert mval_rank.category == "m_value_like"
        assert mval_rank.score < beta_rank.score
        assert mval_rank.score >= BASE_SCORES["m_value_like"]

    def test_filename_pvalue_hint_caps_category_at_matrix_like(self):
        rank = _classify_and_score("https://x/GSE12345_detection_pvalues.txt", 250_000_000, _sniff_text(BETA_PREFIX), True)
        assert rank.category == "matrix_like"
        assert any("detection p-values" in reason for reason in rank.reasons)

    def test_signal_filename_with_beta_values_content_stays_beta(self):
        rank = _classify_and_score("https://x/GSE12345_signal_beta.txt", 250_000_000, _sniff_text(BETA_PREFIX), True)
        assert rank.category == "beta_like"

    def test_xlsx_is_unsupported_without_sniffing(self):
        rank = _classify_and_score("https://x/data.xlsx", None, None, False)
        assert rank.category == "unsupported_format"
        assert rank.sniffed is False

    def test_tar_archive_is_unsupported(self):
        rank = _classify_and_score("https://x/GSE12345_RAW.tar", None, None, False)
        assert rank.category == "unsupported_format"
        assert any("archive" in reason for reason in rank.reasons)

    def test_idat_is_signal_intensities(self):
        rank = _classify_and_score("https://x/sample_R01C01.idat", None, None, False)
        assert rank.category == "signal_intensities"

    def test_small_matrix_file_is_penalized(self):
        big = _classify_and_score(self.URL_BETA, 250_000_000, _sniff_text(BETA_PREFIX), True)
        small = _classify_and_score(self.URL_BETA, 500_000, _sniff_text(BETA_PREFIX), True)
        assert small.score < big.score
        assert any("small" in reason for reason in small.reasons)

    def test_score_stays_within_bounds(self):
        rank = _classify_and_score("https://x/GSE12345_beta_proc_normalized.txt", 250_000_000, _sniff_text(BETA_PREFIX), True)
        assert 0.0 <= rank.score <= 1.0


class TestRankSupplementaryFiles:
    def _rank(self, urls, prefix_by_url=None, size_by_url=None):
        prefix_by_url = prefix_by_url or {}
        size_by_url = size_by_url or {}

        def _fake_size(url):
            return size_by_url.get(url)

        def _fake_fetch(url, n_bytes):
            prefix = prefix_by_url.get(url)
            if prefix is None:
                return None
            return prefix.encode("utf-8") if isinstance(prefix, str) else prefix

        with (
            patch("methylcurate.tools.geo.supplementary_file_ranking._file_size", side_effect=_fake_size),
            patch("methylcurate.tools.geo.supplementary_file_ranking._fetch_prefix", side_effect=_fake_fetch),
        ):
            return rank_supplementary_files("GSE12345", urls, sniff_bytes=65536)

    def test_ranking_orders_beta_first_and_signal_last(self):
        urls = [
            "https://x/GSE12345_signal_intensities.txt",
            "https://x/GSE12345_RAW.tar",
            "https://x/GSE12345_beta.txt",
        ]
        ranking = self._rank(
            urls,
            prefix_by_url={
                urls[0]: SIGNAL_PREFIX,
                urls[2]: BETA_PREFIX,
            },
        )
        assert [rank.id for rank in ranking.ranks] == [
            "GSE12345_beta.txt",
            "GSE12345_RAW.tar",
            "GSE12345_signal_intensities.txt",
        ]
        assert ranking.ranks[0].category == "beta_like"
        assert ranking.ranks[-1].category == "signal_intensities"

    def test_ranking_reports_warning_when_prefix_unavailable(self):
        urls = ["https://x/GSE12345_beta.txt"]
        ranking = self._rank(urls, prefix_by_url={})
        assert ranking.warnings
        assert "name-based ranking" in ranking.warnings[0]
        assert ranking.ranks[0].sniffed is False

    def test_ranking_is_deterministic_with_stable_ties(self):
        urls = [
            "https://x/GSE12345_b.txt",
            "https://x/GSE12345_a.txt",
        ]
        first = self._rank(urls)
        second = self._rank(urls)
        assert [rank.id for rank in first.ranks] == [rank.id for rank in second.ranks]
        assert [rank.id for rank in first.ranks] == ["GSE12345_a.txt", "GSE12345_b.txt"]

    def test_all_candidates_are_ranked(self):
        urls = [f"https://x/GSE12345_file{i}.txt" for i in range(5)]
        ranking = self._rank(urls)
        assert len(ranking.ranks) == 5
        assert {rank.id for rank in ranking.ranks} == {os.path.basename(url) for url in urls}

    def test_gzip_candidates_are_sniffed(self):
        urls = ["https://x/GSE12345_beta.txt.gz"]
        ranking = self._rank(
            urls,
            prefix_by_url={urls[0]: gzip.compress(BETA_PREFIX.encode("utf-8"))[:2048]},
        )
        assert ranking.ranks[0].sniffed is True
        assert ranking.ranks[0].category == "beta_like"


class TestRankingContracts:
    def test_rank_model_validates_score_bounds(self):
        with pytest.raises(ValueError):
            SupplementaryFileRank(id="a.txt", url="https://x/a.txt", score=1.5)

    def test_ranking_sort_order_is_preserved_in_options(self):
        ranking = SupplementaryFileRanking(
            accession="GSE12345",
            ranks=[
                SupplementaryFileRank(id="beta.txt", url="https://x/beta.txt", category="beta_like", score=1.0, reasons=["probe IDs detected"]),
                SupplementaryFileRank(id="signal.txt", url="https://x/signal.txt", category="signal_intensities", score=0.05),
            ],
        )
        options = build_ranked_supplementary_file_options(ranking)
        assert [option.id for option in options] == ["beta.txt", "signal.txt"]
        assert options[0].description is not None
        assert "probe IDs detected" in options[0].description

    def test_option_description_carries_category_size_and_reasons(self):
        rank = SupplementaryFileRank(
            id="beta.txt",
            url="https://x/beta.txt",
            size_bytes=245_000_000,
            category="beta_like",
            score=0.95,
            reasons=["probe IDs detected in the first column"],
        )
        description = describe_supplementary_file_rank(rank)
        assert CATEGORY_LABELS["beta_like"] in description
        assert "233.7 MB" in description
        assert "probe IDs detected" in description

    def test_option_description_handles_missing_size(self):
        rank = SupplementaryFileRank(id="a.txt", url="https://x/a.txt", category="unknown", score=0.35)
        description = describe_supplementary_file_rank(rank)
        assert "unknown size" in description
        assert "no detailed evidence" in description
