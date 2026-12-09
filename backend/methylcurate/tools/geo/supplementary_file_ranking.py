"""Rank GEO supplementary files by likelihood of being a beta/M-value matrix.

When a GEO dataset's SOFT file lacks embedded methylation data, the
available supplementary files must be downloaded instead. Datasets often
offer several files (processed beta matrices, M-value matrices, raw
signal intensities, IDAT archives), and downloading every candidate is
too costly. This module performs a cheap, deterministic assessment of
each candidate:

1. A HEAD request collects the total file size.
2. Only delimited candidates (.csv/.txt/.tsv, optionally .gz) have their
   first ``sniff_bytes`` bytes downloaded via an HTTP Range request.
3. The prefix is partially decompressed when gzipped and inspected with
   the same cheap checks used elsewhere in the pipeline: header line and
   delimiter detection, Illumina probe-ID detection, and value-range
   analysis (beta values live in [0, 1]; M values are negative-capable
   and bounded; signal intensities are large and positive).
4. Each file receives a category and a score with human-readable
   reasons. Signal-intensity files and formats the pipeline cannot
   parse are ranked at the bottom.

Every per-file network failure degrades gracefully to name/extension
based ranking instead of failing the workflow.
"""

__all__ = [
    "rank_supplementary_files",
    "SniffError",
    "SniffResult",
    "SNIFFABLE_EXTENSIONS",
    "UNSUPPORTED_EXTENSIONS",
    "ARCHIVE_EXTENSIONS",
    "BASE_SCORES",
]

import os
import re
import zlib
from dataclasses import dataclass, field
from urllib.parse import urlparse

import requests

from ...contracts.geo import (
    SupplementaryFileCategory,
    SupplementaryFileRank,
    SupplementaryFileRanking,
)
from ...utils.helper import PROBE_PREFIXES, format_file_size
from .download_softfile import ftp_to_https
from .extract_supplementary_data import _identify_delimiter

# Delimited text formats eligible for content sniffing (plus .gz variants).
SNIFFABLE_EXTENSIONS = {".csv", ".txt", ".tsv", ".csv.gz", ".txt.gz", ".tsv.gz"}

# Formats the supplementary formatter cannot parse.
UNSUPPORTED_EXTENSIONS = {
    ".xlsx",
    ".xls",
    ".rda",
    ".rdata",
    ".sav",
    ".dta",
    ".h5",
    ".hdf5",
    ".mat",
    ".npy",
    ".npz",
    ".pdf",
    ".doc",
    ".docx",
}

# Archives (typically RAW.tar of IDAT files or similar).
ARCHIVE_EXTENSIONS = {".tar", ".tar.gz", ".tgz", ".zip", ".rar", ".7z"}

# Raw bead-intensity files.
SIGNAL_EXTENSIONS = {".idat"}

# Base scores per category; higher means more likely the sought matrix.
BASE_SCORES: dict[SupplementaryFileCategory, float] = {
    "beta_like": 1.0,
    "m_value_like": 0.85,
    "matrix_like": 0.6,
    "unknown": 0.35,
    "unsupported_format": 0.15,
    "signal_intensities": 0.05,
}

# Fraction of sampled first-column values (or header columns) that must
# start with an Illumina probe prefix to count as probe-like.
PROBE_FRACTION_THRESHOLD = 0.8
# Fraction of sampled numeric values that must sit in [0, 1] for a
# probe-like file to be classified beta-like.
BETA_UNIT_INTERVAL_FRACTION = 0.95

_MAX_SNIFF_LINES = 250
_MAX_HEADER_SCAN_LINES = 20
_MAX_NUMERIC_SAMPLES = 1000
_MAX_DECOMPRESSED_BYTES = 1024 * 1024
_SMALL_FILE_BYTES = 1024 * 1024
_VERY_LARGE_FILE_BYTES = 100 * 1024**3

_REQUEST_TIMEOUT = (10, 30)

_METHYLATED_RE = re.compile(r"(?<!un)meth(ylated)?", re.IGNORECASE)
_UNMETHYLATED_RE = re.compile(r"unmeth(ylated)?", re.IGNORECASE)
_SIGNAL_RE = re.compile(r"signal|intensity", re.IGNORECASE)

# Filename hints are anchored on separators (e.g. "_beta.txt", "-mval.csv")
# because "_" and "-" are word characters and \b boundaries would miss them.
_NAME_SEP = r"(?:^|[_\-. ])"
_NAME_BETA_RE = re.compile(rf"{_NAME_SEP}beta|{_NAME_SEP}b.?val", re.IGNORECASE)
_NAME_MVAL_RE = re.compile(rf"{_NAME_SEP}m.?(?:val|value)", re.IGNORECASE)
_NAME_PROCESSED_RE = re.compile(r"proc|process|normal", re.IGNORECASE)
_NAME_SIGNAL_RE = re.compile(rf"{_NAME_SEP}(?:signal|intensity|green|red)|idat", re.IGNORECASE)
_NAME_RAW_RE = re.compile(rf"{_NAME_SEP}raw", re.IGNORECASE)
_NAME_PVAL_RE = re.compile(rf"{_NAME_SEP}p.?(?:val|value)|detect", re.IGNORECASE)


class SniffError(ValueError):
    """Raised when a file prefix cannot be interpreted as a delimited table."""


@dataclass
class SniffResult:
    """Cheap structural facts extracted from a file's leading bytes.

    Attributes:
        delimiter: Detected field delimiter of the header line.
        header_columns: Lowercased header column names.
        probe_like_fraction: Fraction of sampled first-column values that
            look like Illumina probe IDs.
        probe_like_header_fraction: Fraction of header columns that look
            like Illumina probe IDs (probes-as-columns layout).
        frac_in_unit_interval: Fraction of sampled numeric values within [0, 1].
        frac_negative: Fraction of sampled numeric values below zero.
        frac_large: Fraction of sampled numeric values with magnitude > 100.
        numeric_fraction: Fraction of sampled non-empty cell strings that
            parsed as numbers.
        n_rows: Number of data rows sampled.
        signal_header: Whether the header looks like methylated/unmethylated
            signal columns.
    """

    delimiter: str
    header_columns: list[str]
    probe_like_fraction: float = 0.0
    probe_like_header_fraction: float = 0.0
    frac_in_unit_interval: float = 0.0
    frac_negative: float = 0.0
    frac_large: float = 0.0
    numeric_fraction: float = 0.0
    n_rows: int = 0
    signal_header: bool = False
    sampled_columns: list[str] = field(default_factory=list)


def _extension_of(url: str) -> str:
    """Return the lowercased extension of a URL's file name.

    Recognizes two-part ``.gz`` extensions (e.g. ``.txt.gz``) and never
    treats an archive suffix as sniffable (``.tar.gz`` -> ``.tar.gz``).
    """
    name = os.path.basename(urlparse(url).path).lower()
    for ext in ARCHIVE_EXTENSIONS:
        if name.endswith(ext):
            return ext
    if name.endswith(".gz"):
        stem = name[: -len(".gz")]
        for ext in (".csv", ".txt", ".tsv"):
            if stem.endswith(ext):
                return f"{ext}.gz"
        return ".gz"
    _, ext = os.path.splitext(name)
    return ext


def _is_sniffable(url: str) -> bool:
    """Return True when the file is a delimited text candidate to sniff."""
    return _extension_of(url) in SNIFFABLE_EXTENSIONS


def _file_size(url: str) -> int | None:
    """Fetch the total file size via a HEAD request, or None on failure."""
    try:
        response = requests.head(ftp_to_https(url), timeout=_REQUEST_TIMEOUT, allow_redirects=True)
        if response.status_code >= 400:
            return None
        content_length = response.headers.get("Content-Length")
        if content_length is None:
            return None
        return int(content_length)
    except (requests.RequestException, ValueError):
        return None


def _fetch_prefix(url: str, n_bytes: int) -> bytes | None:
    """Download the first ``n_bytes`` of a file via an HTTP Range request.

    Falls back to truncating a full response when the server ignores the
    Range header. Returns None on any request failure.
    """
    try:
        headers = {"Range": f"bytes=0-{n_bytes - 1}"}
        response = requests.get(ftp_to_https(url), headers=headers, timeout=_REQUEST_TIMEOUT, allow_redirects=True, stream=True)
        with response:
            if response.status_code >= 400:
                return None
            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_content(chunk_size=64 * 1024):
                if not chunk:
                    continue
                chunks.append(chunk)
                total += len(chunk)
                if total >= n_bytes:
                    break
        raw = b"".join(chunks)
        return raw[:n_bytes]
    except requests.RequestException:
        return None


def _decompress_gzip_prefix(raw: bytes, max_out: int = _MAX_DECOMPRESSED_BYTES) -> bytes:
    """Partially inflate a gzip byte prefix, bounding the output size."""
    decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
    out = decompressor.decompress(raw, max_out)
    return out


def _to_text(raw: bytes, url: str) -> str | None:
    """Decode a downloaded prefix as text, inflating gzip when needed.

    Returns None when the bytes cannot be turned into usable text.
    """
    try:
        if url.lower().endswith(".gz"):
            try:
                decoded = _decompress_gzip_prefix(raw)
            except zlib.error:
                # Some files carry a .gz name but are stored plain; fall
                # back to decoding the raw bytes.
                decoded = raw
        else:
            decoded = raw
        return decoded.decode("utf-8", errors="replace")
    except Exception:
        return None


def _sniff_text(text: str) -> SniffResult:
    """Extract cheap structural facts from a file prefix.

    Mirrors the quick processed-matrix check used by the formatter:
    find the header line (first non-comment, non-empty line within 20
    lines), detect the delimiter, then sample data rows to measure
    probe-likeness and value ranges.

    Args:
        text: The decoded prefix of the file.

    Returns:
        A SniffResult with the extracted facts.

    Raises:
        SniffError: When no header line or delimiter can be found.
    """
    lines = text.splitlines()
    header_idx: int | None = None
    header_line: str | None = None
    for i, line in enumerate(lines[:_MAX_HEADER_SCAN_LINES]):
        if line.startswith("#") or line.strip() == "":
            continue
        header_idx = i
        header_line = line
        break
    if header_idx is None or header_line is None:
        raise SniffError("no header line within the first lines of the file")
    try:
        delimiter = _identify_delimiter(header_line)
    except ValueError as e:
        raise SniffError(f"unable to identify delimiter: {e}") from e
    header_columns = [c.strip().lower() for c in header_line.rstrip("\r\n").split(delimiter)]

    probe_header = sum(1 for c in header_columns if c.startswith(PROBE_PREFIXES))
    probe_like_header_fraction = probe_header / len(header_columns) if header_columns else 0.0

    n_meth = sum(1 for c in header_columns if _METHYLATED_RE.search(c))
    n_unmeth = sum(1 for c in header_columns if _UNMETHYLATED_RE.search(c))
    n_signal = sum(1 for c in header_columns if _SIGNAL_RE.search(c))
    signal_header = (n_meth >= 1 and n_unmeth >= 1) or n_signal >= 2

    first_col_values: list[str] = []
    numeric_samples: list[float] = []
    cells_attempted = 0
    n_rows = 0
    for line in lines[header_idx + 1 : header_idx + 1 + _MAX_SNIFF_LINES]:
        if line.strip() == "" or line.startswith("#"):
            continue
        fields = line.rstrip("\r\n").split(delimiter)
        if not fields:
            continue
        first = fields[0].strip().strip('"').lower()
        if first:
            first_col_values.append(first)
        n_rows += 1
        for raw in fields[1 : min(5, len(fields))]:
            raw = raw.strip().strip('"')
            if not raw:
                continue
            cells_attempted += 1
            try:
                numeric_samples.append(float(raw))
            except ValueError:
                continue
            if len(numeric_samples) >= _MAX_NUMERIC_SAMPLES:
                break
        if len(numeric_samples) >= _MAX_NUMERIC_SAMPLES:
            break

    probe_like = sum(1 for v in first_col_values if v.startswith(PROBE_PREFIXES))
    probe_like_fraction = probe_like / len(first_col_values) if first_col_values else 0.0

    n = len(numeric_samples)
    if n:
        frac_unit = sum(1 for v in numeric_samples if 0.0 <= v <= 1.0) / n
        frac_neg = sum(1 for v in numeric_samples if v < 0.0) / n
        frac_large = sum(1 for v in numeric_samples if abs(v) > 100.0) / n
        numeric_fraction = n / cells_attempted if cells_attempted else 0.0
    else:
        frac_unit = frac_neg = frac_large = numeric_fraction = 0.0

    sampled_columns = header_columns[1 : min(5, len(header_columns))]

    return SniffResult(
        delimiter=delimiter,
        header_columns=header_columns,
        probe_like_fraction=probe_like_fraction,
        probe_like_header_fraction=probe_like_header_fraction,
        frac_in_unit_interval=frac_unit,
        frac_negative=frac_neg,
        frac_large=frac_large,
        numeric_fraction=numeric_fraction,
        n_rows=n_rows,
        signal_header=signal_header,
        sampled_columns=sampled_columns,
    )


def _classify_and_score(
    url: str,
    size: int | None,
    sniff: SniffResult | None,
    sniffed: bool,
) -> SupplementaryFileRank:
    """Assign a category and score to one candidate file.

    Sniffed evidence takes precedence over filename hints; filename hints
    then adjust the base score of the category within a small range so
    categories stay well separated. Ties resolve deterministically by
    basename downstream.

    Args:
        url: The source URL of the file.
        size: Total file size in bytes, or None when unavailable.
        sniff: The sniff result when content was inspected, else None.
        sniffed: Whether the content was partially downloaded and parsed.

    Returns:
        A SupplementaryFileRank with category, score, and reasons.
    """
    basename = os.path.basename(urlparse(url).path)
    name = basename.lower()
    ext = _extension_of(url)
    reasons: list[str] = []

    name_beta = bool(_NAME_BETA_RE.search(name))
    name_mval = bool(_NAME_MVAL_RE.search(name))
    name_processed = bool(_NAME_PROCESSED_RE.search(name))
    name_signal = bool(_NAME_SIGNAL_RE.search(name))
    name_raw = bool(_NAME_RAW_RE.search(name))
    name_pval = bool(_NAME_PVAL_RE.search(name))

    if sniffed and sniff is not None:
        if sniff.signal_header:
            category: SupplementaryFileCategory = "signal_intensities"
            reasons.append("header contains methylated/unmethylated signal columns")
        elif sniff.frac_large > 0.5 and sniff.frac_negative == 0.0 and sniff.numeric_fraction > 0.5:
            category = "signal_intensities"
            reasons.append("sampled values look like raw signal intensities")
        elif sniff.probe_like_fraction >= PROBE_FRACTION_THRESHOLD or sniff.probe_like_header_fraction >= PROBE_FRACTION_THRESHOLD:
            if sniff.probe_like_fraction >= PROBE_FRACTION_THRESHOLD:
                reasons.append("probe IDs detected in the first column")
            else:
                reasons.append("probe IDs detected in the header columns")
            if name_pval:
                category = "matrix_like"
                reasons.append("filename suggests detection p-values rather than beta values")
            elif sniff.frac_negative > 0.0 and sniff.frac_large == 0.0:
                category = "m_value_like"
                reasons.append("negative values are consistent with M values")
            elif sniff.frac_in_unit_interval >= BETA_UNIT_INTERVAL_FRACTION:
                category = "beta_like"
                reasons.append("values within [0,1] are consistent with beta values")
            else:
                category = "matrix_like"
                reasons.append("value range is not clearly beta or M values")
        else:
            category = "unknown"
            reasons.append("no probe-ID column detected in the sampled prefix")
    else:
        if ext in SIGNAL_EXTENSIONS:
            category = "signal_intensities"
            reasons.append("IDAT files contain raw bead-intensity data")
        elif ext in ARCHIVE_EXTENSIONS:
            category = "unsupported_format"
            reasons.append("archive file (usually contains raw IDAT files)")
        elif ext in UNSUPPORTED_EXTENSIONS:
            category = "unsupported_format"
            reasons.append(f"{ext} files cannot be processed automatically")
        else:
            category = "unknown"
            reasons.append("file contents could not be inspected")
        if not _is_sniffable(url) and ext not in UNSUPPORTED_EXTENSIONS and ext not in ARCHIVE_EXTENSIONS and ext not in SIGNAL_EXTENSIONS:
            reasons.append(f"unsupported file extension {ext or '(none)'}")

    score = BASE_SCORES[category]

    if name_beta and category == "beta_like":
        reasons.append("filename mentions beta values")
        score += 0.03
    if name_mval and category == "m_value_like":
        reasons.append("filename mentions M values")
        score += 0.03
    if name_processed and category in {"beta_like", "m_value_like", "matrix_like"}:
        reasons.append("filename suggests processed data")
        score += 0.02
    if name_signal and category != "signal_intensities":
        reasons.append("filename suggests signal or intensity data")
        score -= 0.05
    if name_raw and category in {"beta_like", "m_value_like", "matrix_like"}:
        reasons.append("filename suggests raw data")
        score -= 0.05
    if size is not None and category in {"beta_like", "m_value_like", "matrix_like"}:
        if size < _SMALL_FILE_BYTES:
            reasons.append(f"file is small ({format_file_size(size)}); processed matrices are usually larger")
            score -= 0.05
        elif size > _VERY_LARGE_FILE_BYTES:
            reasons.append(f"file is very large ({format_file_size(size)}); likely raw or signal data")
            score -= 0.05

    score = min(1.0, max(0.0, score))

    return SupplementaryFileRank(
        id=basename,
        url=url,
        size_bytes=size,
        category=category,
        score=score,
        reasons=reasons,
        sniffed=sniffed,
    )


def rank_supplementary_files(accession_code: str, urls: list[str], sniff_bytes: int = 65536) -> SupplementaryFileRanking:
    """Rank a dataset's supplementary files by likelihood of holding the sought matrix.

    Collects each file's size via HEAD requests, partially downloads and
    inspects the leading bytes of delimited candidates, and scores every
    file deterministically. Signal-intensity files and unparseable
    formats rank at the bottom. Per-file failures degrade to
    name/extension-based ranking and are recorded as warnings.

    Args:
        accession_code: GEO accession code the files belong to.
        urls: Supplementary file URLs to rank.
        sniff_bytes: Number of leading bytes to download per sniffable file.

    Returns:
        A SupplementaryFileRanking whose ranks are sorted by descending
        score (ties broken by id).
    """
    ranks: list[SupplementaryFileRank] = []
    warnings: list[str] = []
    for url in urls:
        size = _file_size(url)
        sniff: SniffResult | None = None
        sniffed = False
        if _is_sniffable(url):
            raw = _fetch_prefix(url, sniff_bytes)
            if raw is None:
                warnings.append(f"Could not fetch prefix of {os.path.basename(urlparse(url).path)}; using name-based ranking")
            else:
                text = _to_text(raw, url)
                if text is None:
                    warnings.append(f"Could not decode prefix of {os.path.basename(urlparse(url).path)}; using name-based ranking")
                else:
                    try:
                        sniff = _sniff_text(text)
                        sniffed = True
                    except SniffError as e:
                        warnings.append(f"Could not interpret prefix of {os.path.basename(urlparse(url).path)} ({e}); using name-based ranking")
        ranks.append(_classify_and_score(url, size, sniff, sniffed))

    ranks.sort(key=lambda rank: (-rank.score, rank.id))
    return SupplementaryFileRanking(accession=accession_code, ranks=ranks, warnings=warnings)  # type: ignore[arg-type]
