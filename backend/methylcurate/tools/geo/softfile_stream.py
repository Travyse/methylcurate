"""Streaming GEO family SOFT file access.

Replaces full-file GEOparse parsing with bounded-memory alternatives:

- :func:`parse_soft_series` streams a family SOFT file once to collect
  series-level and per-sample metadata (skipping data tables).
- :func:`extract_soft_methylation` streams a family SOFT file once to
  extract per-sample methylation tables, holding one sample's table in
  memory at a time.
- :func:`download_family_soft` downloads a GSE family SOFT file from
  NCBI using the same URL layout and on-disk naming GEOparse uses.

The extracted structures duck-type the subset of the GEOparse GSE/GSM
interfaces consumed by ``download_softfile`` (``metadata``, ``gsms``).
"""

from __future__ import annotations

import gzip
import io
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

__all__ = [
    "SoftSample",
    "SoftSeries",
    "download_family_soft",
    "extract_soft_methylation",
    "parse_soft_series",
]

_FAMILY_SOFT_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/{range_subdir}/{accession}/soft/{accession}_family.soft.gz"
_SOFT_ATTR_RE = re.compile(r"!\w*?_")
_DETECTION_THRESHOLD = 0.05


@dataclass
class SoftSample:
    """Metadata for a single GSM sample parsed from a family SOFT file.

    Attributes:
        metadata: Mapping of attribute key to the list of values seen
            for that key, mirroring GEOparse's ``GSM.metadata`` shape.
    """

    metadata: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class SoftSeries:
    """Series-level and sample-level metadata from a family SOFT file.

    Attributes:
        name: Series accession (e.g. ``"GSE144858"``).
        metadata: Mapping of series attribute key to the list of
            values seen for that key, mirroring GEOparse's
            ``GSE.metadata`` shape.
        gsms: Mapping of GSM accession to its :class:`SoftSample`.
    """

    name: str = ""
    metadata: dict[str, list[str]] = field(default_factory=dict)
    gsms: dict[str, SoftSample] = field(default_factory=dict)


def _open_soft(soft_file_path: str) -> Any:
    """Open a SOFT file (plain or gzipped) for text streaming.

    Args:
        soft_file_path: Path to the SOFT file (``.gz`` files are
            transparently decompressed).

    Returns:
        A text-mode file object.
    """
    if soft_file_path.endswith(".gz"):
        return gzip.open(soft_file_path, "rt", errors="ignore")
    return open(soft_file_path, errors="ignore")


def _split_entity_line(line: str) -> tuple[str, str]:
    """Split a ``^``-prefixed SOFT entity line into type and name.

    Args:
        line: A SOFT line such as ``^SAMPLE = GSM4309801``.

    Returns:
        A tuple of ``(entity_type, entity_name)``.
    """
    stripped = line.strip()[1:]
    parts = stripped.split("=", 1)
    if len(parts) == 2 and parts[1].strip():
        return parts[0].strip(), parts[1].strip()
    return parts[0].strip(), ""


def _split_attribute_line(line: str) -> tuple[str, str]:
    """Split a ``!``-prefixed SOFT attribute line into key and value.

    Replicates GEOparse's ``__parse_entry`` semantics: the ``!`` and
    leading entity prefix (e.g. ``Sample_``) are stripped, then the
    remainder is split on the first ``=``.

    Args:
        line: A SOFT attribute line such as
            ``!Sample_title = control sample``.

    Returns:
        A tuple of ``(key, value)``.
    """
    stripped = _SOFT_ATTR_RE.sub("", line.rstrip())
    parts = stripped.split("=", 1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return parts[0].strip(), ""


def parse_soft_series(soft_file_path: str) -> SoftSeries:
    """Stream a family SOFT file and collect series and sample metadata.

    Performs a single line-by-line pass, skipping data table blocks
    entirely, so peak memory stays proportional to metadata size rather
    than file size.

    Args:
        soft_file_path: Path to a GEO family SOFT file (plain or
            gzipped).

    Returns:
        A :class:`SoftSeries` with the series name, series metadata,
        and per-sample metadata, mirroring the GEOparse GSE attribute
        shapes consumed downstream.
    """
    series = SoftSeries()
    current_sample: SoftSample | None = None
    in_table = False
    with _open_soft(soft_file_path) as f:
        for line in f:
            if in_table:
                if "_table_end" in line:
                    in_table = False
                continue
            if line.startswith("^"):
                entity, name = _split_entity_line(line)
                if entity == "SERIES":
                    series.name = name
                    current_sample = None
                elif entity == "SAMPLE":
                    current_sample = SoftSample()
                    series.gsms[name] = current_sample
                else:
                    current_sample = None
            elif line.startswith("!"):
                if "_table_begin" in line:
                    in_table = True
                elif line.startswith("!Series_"):
                    key, value = _split_attribute_line(line)
                    series.metadata.setdefault(key, []).append(value)
                elif line.startswith("!Sample_") and current_sample is not None:
                    key, value = _split_attribute_line(line)
                    current_sample.metadata.setdefault(key, []).append(value)
    return series


def _series_from_sample_table(table_lines: list[str]) -> pd.DataFrame:
    """Parse buffered sample-table lines into a DataFrame.

    Applies GEOparse's ``parse_table_data`` filtering: lines starting
    with ``^``, ``!``, or ``#`` and blank lines are dropped, and the
    remaining tab-separated lines are parsed with ``pd.read_csv``.

    Args:
        table_lines: Buffered table lines between the
            ``!sample_table_begin`` and ``!sample_table_end`` markers.

    Returns:
        The parsed DataFrame, or an empty DataFrame when no data rows
        remain.
    """
    data = "\n".join([line for line in table_lines if not line.startswith(("^", "!", "#")) and line.strip()])
    if not data:
        return pd.DataFrame()
    return pd.read_csv(io.StringIO(data), sep="\t")


def _sample_values_array(
    sample_name: str,
    table: pd.DataFrame,
    detection_pval_threshold: float,
    probe_index: dict[str, int],
    probe_names: list[str],
) -> np.ndarray | None:
    """Extract a sample's filtered VALUE array aligned to the probe index.

    Replicates the per-sample behavior of the previous
    ``_cache_methylation_data``: rows are filtered on the first
    detection-p-value column when present, then VALUE/ID_REF are kept.
    Probe IDs are assigned integer positions in ``probe_index``
    (first-appearance order) and the sample's values are stored in a
    float32 array over that index, so repeated probes across samples
    share one string object instead of one per sample.

    Args:
        sample_name: GSM accession of the sample.
        table: The sample's parsed data table.
        detection_pval_threshold: Rows with detection p-value at or
            above this threshold are dropped.
        probe_index: Mutable mapping of probe ID to its integer
            position in the unified probe set.
        probe_names: Mutable list of probe IDs in first-appearance
            order; extended with new probes encountered in ``table``.

    Returns:
        A float32 array of length ``len(probe_index)`` holding the
        sample's values (NaN for probes the sample does not cover), or
        None when the sample contributes no usable rows.
    """
    if table is None or len(table.columns.tolist()) < 1:
        return None

    detection_cols = [x for x in table.columns if "detection" in x.lower()]
    if len(detection_cols) > 0:
        table = table[table[detection_cols[0]] <= detection_pval_threshold]
    else:
        print(f"\nNo detection columns found: {table.columns.tolist()}")

    if table.empty or len(table.columns.tolist()) < 1:
        return None

    values = table["VALUE"].to_numpy(dtype=np.float32)
    probes = table["ID_REF"].tolist()
    for probe in probes:
        if probe not in probe_index:
            probe_index[probe] = len(probe_names)
            probe_names.append(probe)

    arr = np.full(len(probe_index), np.nan, dtype=np.float32)
    for i, probe in enumerate(probes):
        arr[probe_index[probe]] = values[i]
    return arr


def extract_soft_methylation(soft_file_path: str, detection_pval_threshold: float = _DETECTION_THRESHOLD) -> pd.DataFrame:
    """Stream a family SOFT file and extract per-sample methylation data.

    Processes one sample's data table at a time, filtering rows by the
    first detection-p-value column at or above
    ``detection_pval_threshold`` and keeping VALUE/ID_REF columns.
    Probe IDs are interned into a single first-appearance-ordered
    index, with each sample contributing a float32 value array over
    that index, so peak memory stays close to the final matrix size.
    The result is samples-x-probes float32, matching the output
    layout of the previous ``_cache_methylation_data`` path.

    Args:
        soft_file_path: Path to a GEO family SOFT file (plain or
            gzipped).
        detection_pval_threshold: Detection p-value cutoff applied
            when detection columns are present.

    Returns:
        A float32 DataFrame indexed by GSM sample accession with CpG
        probe IDs as columns, or an empty DataFrame when no sample has
        usable methylation data.
    """
    sample_names: list[str] = []
    sample_arrays: list[np.ndarray] = []
    probe_index: dict[str, int] = {}
    probe_names: list[str] = []
    entity = ""
    sample_name: str | None = None
    in_table = False
    table_lines: list[str] = []
    with _open_soft(soft_file_path) as f:
        for line in f:
            if in_table:
                if "_table_end" in line:
                    in_table = False
                    if entity == "SAMPLE" and sample_name is not None:
                        table = _series_from_sample_table(table_lines)
                        arr = _sample_values_array(sample_name, table, detection_pval_threshold, probe_index, probe_names)
                        if arr is not None:
                            sample_names.append(sample_name)
                            sample_arrays.append(arr)
                    table_lines = []
                else:
                    stripped = line.rstrip()
                    if not stripped.startswith(("^", "!", "#")) and stripped.strip():
                        table_lines.append(stripped)
                continue
            if line.startswith("^"):
                entity, name = _split_entity_line(line)
                sample_name = name if entity == "SAMPLE" else None
            elif line.startswith("!") and "_table_begin" in line:
                in_table = True
                table_lines = []

    if not sample_arrays:
        return pd.DataFrame()

    n_probes = len(probe_names)
    padded = [np.pad(arr, (0, n_probes - len(arr)), constant_values=np.nan) if len(arr) < n_probes else arr for arr in sample_arrays]
    matrix = np.vstack(padded)
    methylation_df = pd.DataFrame(matrix, index=pd.Index(sample_names, name="Sample"), columns=pd.Index(probe_names))
    return methylation_df.astype(np.float32, copy=False)


def download_family_soft(accession: str, destdir: str, max_retries: int = 3, chunk_size: int = 1024 * 1024) -> str:
    """Download a GSE family SOFT file from NCBI.

    Uses the same URL layout and destination filename as GEOparse, so
    existing cached files are reused transparently. Downloads stream to
    a temporary ``.part`` file that is atomically renamed on success,
    preventing partial files from poisoning the cache.

    Args:
        accession: GEO series accession (e.g. ``"GSE144858"``).
        destdir: Destination directory for the downloaded file.
        max_retries: Maximum download attempts before raising.
        chunk_size: Stream read chunk size in bytes.

    Returns:
        The path to the downloaded family SOFT file.

    Raises:
        ValueError: If the accession is not a GSE identifier.
        RuntimeError: If the download fails after all retries.
    """
    accession = accession.upper()
    if not accession.startswith("GSE"):
        raise ValueError(f"Only GSE family SOFT downloads are supported, got {accession}")
    range_subdir = re.sub(r"\d{1,3}$", "nnn", accession)
    url = _FAMILY_SOFT_URL.format(range_subdir=range_subdir, accession=accession)
    os.makedirs(destdir, exist_ok=True)
    dest_path = os.path.join(destdir, f"{accession}_family.soft.gz")
    if os.path.exists(dest_path):
        print(f"Soft file already exists for {accession} at {dest_path}, skipping download.")
        return dest_path

    part_path = dest_path + ".part"
    error: Exception | None = None
    for _attempt in range(1, max_retries + 1):
        try:
            with requests.get(url, stream=True, timeout=(10, 60)) as r:
                r.raise_for_status()
                total = int(r.headers.get("Content-Length") or 0)
                with (
                    open(part_path, "wb") as f,
                    tqdm(total=total, unit="B", unit_scale=True, desc=f"{accession}:family.soft.gz", leave=True) as bar,
                ):
                    for chunk in r.iter_content(chunk_size=chunk_size):
                        if not chunk:
                            continue
                        f.write(chunk)
                        bar.update(len(chunk))
            os.replace(part_path, dest_path)
            print(f"Download completed: {dest_path}")
            return dest_path
        except Exception as e:
            error = e
            print(f"Error downloading {accession} family SOFT file (attempt {_attempt}/{max_retries}): {e}")
            if os.path.exists(part_path):
                os.remove(part_path)
            time.sleep(3)
    raise RuntimeError(f"Failed to download {accession} family SOFT file after {max_retries} retries: {error}")
