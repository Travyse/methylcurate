__all__ = [
    "format_individual_methylation_data",
    "_create_subject_id_mapping",
]
import asyncio
import gc
import gzip
import json
import os
import re
import time
import uuid
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from ollama._types import ResponseError
from pydantic import ValidationError
from rapidfuzz import fuzz, process

from ...agent.graphs.deps import Deps
from ...agent.llm.logged_client import (
    _extract_token_usage,
    _message_count,
    _message_sha256,
    _render_preview,
    _schema_name,
)
from ...contracts.common import ArtifactRef
from ...contracts.geo import (
    ForcedSampleDataResolution,
    LexFeat,
    SampleDataResolution,
)
from ...utils.error_codes import LLM_VALIDATION_FAILURE
from ...utils.examples import (
    generate_column_interpretation_examples,
    generate_column_interpretation_examples_no_detection,
)
from ...utils.helper import PROBE_PREFIXES, compute_sha256, consolidate_artifacts, validate_methylation_probe_columns, write_feather
from ...utils.memory import snapshot as mem_snap
from ...utils.memory import trim_heap
from ...utils.prompting import (
    generate_infer_methylation_data_column_scheme_alt_prompt,
    generate_infer_methylation_data_column_scheme_prompt,
)
from .extract_sample_level_metadata import _merge_to_dataframe

CALL_TIMEOUT = 180
GLOBAL_RETRY_LIMIT = 5
DETECTION_CHUNK_SIZE = 10_000
UNEXPLAINED_RATE_THRESHOLD = 0.01


def _check_for_cpg_probes(sample_data: pd.DataFrame) -> dict[str, bool]:
    """Determine whether CpG probes are in rows or columns.

    Counts how many indices and column headers contain "cg" and returns
    a dict indicating the predominant layout.

    Args:
        sample_data: A methylation data DataFrame.

    Returns:
        A dict with keys "columns" and "rows", each True if that axis
        contains the majority of CpG probe identifiers.
    """
    cols = np.asarray(sample_data.columns, dtype=str)
    rows = np.asarray(sample_data.index, dtype=str)

    n_cg_cols = (np.char.find(np.char.lower(cols), "cg") >= 0).sum()
    n_cg_rows = (np.char.find(np.char.lower(rows), "cg") >= 0).sum()

    return {
        "columns": n_cg_cols > n_cg_rows,
        "rows": n_cg_rows > n_cg_cols,
    }


def _check_for_detection_columns(sample_data: pd.DataFrame) -> bool:
    """Heuristic check for presence of detection p-value columns.

    Returns True when the number of columns is less than the number of
    rows, which suggests paired beta/detection columns rather than a
    matrix with CpG probes as rows.

    Args:
        sample_data: A methylation data DataFrame.

    Returns:
        True if detection columns are likely present.
    """
    columns = sample_data.columns.tolist()
    # detection_cols = [col for col in columns if "detect" in col.lower()] # May not have detect in the name
    columns_lt_rows = len(columns) < len(sample_data.index)  # There will almost certainly be more probes than samples
    # columns_even = len(columns) % 2 == 0 # Thoughts, doesn't necessarily have to be so
    return columns_lt_rows


def _filter_detection_chunk(
    chunk: pd.DataFrame,
    beta_cols: list[str],
    det_cols: list[str],
    det_pat: re.Pattern | None,
) -> np.ndarray:
    """Apply the detection p-value filter to one probe chunk.

    Args:
        chunk: A DataFrame indexed by probe IDs with lowercased columns.
        beta_cols: Beta-value column names.
        det_cols: Detection p-value column names aligned to beta_cols.
        det_pat: Compiled detection pattern (None disables filtering).

    Returns:
        An (n_samples, n_chunk_probes) float32 array of filtered values.
    """
    chunk_beta = chunk[beta_cols].to_numpy()
    if det_pat and det_cols:
        chunk_det = chunk[det_cols].to_numpy()
        mask = np.where(np.array_equal(chunk_beta, chunk_det), 0.0, chunk_det) < 0.05
        filtered = np.where(mask, chunk_beta, np.nan)
    else:
        filtered = chunk_beta
    return np.ascontiguousarray(filtered.T, dtype=np.float32)


def _assemble_methylation_matrix(
    blocks: list[np.ndarray],
    probe_names: list[str],
    beta_cols: list[str],
) -> pd.DataFrame:
    """Concatenate per-chunk blocks into the final sample-x-probe matrix."""
    mat = np.concatenate(blocks, axis=1) if blocks else np.empty((len(beta_cols), 0), np.float32)
    methylation_df = pd.DataFrame(mat, index=pd.Index(beta_cols), columns=pd.Index(probe_names))
    methylation_df.columns = methylation_df.columns.astype(str)
    return methylation_df


def _run_chunked_detection_filter(
    sample_data: pd.DataFrame,
    beta_cols: list[str],
    det_cols: list[str],
    det_pat: re.Pattern | None,
) -> pd.DataFrame:
    """Filter detection p-values chunk-by-chunk and assemble in memory.

    Processes the probe axis in bounded-size chunks to limit peak
    intermediate memory, then concatenates the per-chunk float32
    blocks with a single in-memory concatenation.

    Args:
        sample_data: A methylation DataFrame (probes as rows).
        beta_cols: Beta-value column names.
        det_cols: Detection p-value column names aligned to beta_cols.
        det_pat: Compiled detection pattern (None disables filtering).

    Returns:
        A samples-x-probes DataFrame of filtered beta values.
    """
    mem_snap("_process_detection_columns:before_chunk_loop")
    n_probes = len(sample_data)
    blocks: list[np.ndarray] = []
    probe_names: list[str] = []

    for chunk_start in range(0, n_probes, DETECTION_CHUNK_SIZE):
        chunk_end = min(chunk_start + DETECTION_CHUNK_SIZE, n_probes)
        chunk_data = sample_data.iloc[chunk_start:chunk_end]
        blocks.append(_filter_detection_chunk(chunk_data, beta_cols, det_cols, det_pat))
        probe_names.extend(str(x) for x in chunk_data.index)
        del chunk_data

    del sample_data
    gc.collect()
    methylation_df = _assemble_methylation_matrix(blocks, probe_names, beta_cols)
    del blocks
    gc.collect()
    mem_snap("_process_detection_columns:after_assembly")
    return methylation_df


async def _process_detection_columns(
    artifact: ArtifactRef,
    sample_data: pd.DataFrame,
    config: RunnableConfig,
    messages: list[AnyMessage],
    *,
    file_path: str | None = None,
    delimiter: str | None = None,
    index_col_name: str | None = None,
) -> tuple[pd.DataFrame, ArtifactRef]:
    """Process methylation data with paired beta and detection p-value columns.

    When *file_path* is provided, streams the file in row-chunks to keep
    peak memory bounded.  Otherwise falls back to the existing in-memory
    path using the provided *sample_data*.

    Args:
        artifact: Artifact reference for the sample data file.
        sample_data: DataFrame used for column-scheme detection (light
            sample when streaming, full data otherwise).
        config: LangChain runnable config providing LLM dependencies.
        messages: Prior conversation messages for context.
        file_path: When set, stream from this file instead of using
            *sample_data* for data processing.
        delimiter: Delimiter for the CSV file (required when *file_path*
            is set).
        index_col_name: Name of the column to use as the probe-ID index
            (required when *file_path* is set).

    Returns:
        A tuple of (filtered_methylation_df, column_scheme_artifact).
    """
    start_time = datetime.now()
    column_scheme, artifact = await _get_column_scheme(artifact, sample_data, config)
    mem_snap("_process_detection_columns:after_column_scheme")
    end_time = datetime.now()
    column_scheme_time_taken = (end_time - start_time).total_seconds()
    print(f"\nTime taken to determine column scheme: {column_scheme_time_taken} seconds\n")

    if all(s.status in ["error", "missing"] for s in [column_scheme.beta_column, column_scheme.detection_column]):
        raise ValueError(f"Unable to determine column scheme for dataset {artifact.accession_code}")

    beta_pat = (
        re.compile(column_scheme.beta_column.pattern, re.IGNORECASE)  # ty: ignore[no-matching-overload]
        if column_scheme.beta_column.status == "resolved"
        else None
    )
    det_pat = (
        re.compile(column_scheme.detection_column.pattern, re.IGNORECASE)  # ty: ignore[no-matching-overload]
        if column_scheme.detection_column.status == "resolved"
        else None
    )

    if not beta_pat:
        return pd.DataFrame(), artifact

    start_time = datetime.now()
    beta_cols = [c for c in sample_data.columns if beta_pat.search(c)]
    det_cols = [c for c in sample_data.columns if det_pat and det_pat.search(c)]
    end_time = datetime.now()
    pattern_matching_time_taken = (end_time - start_time).total_seconds()
    print(f"\nTime taken to identify columns based on patterns: {pattern_matching_time_taken} seconds\n")

    if det_pat and det_cols:
        start_time = datetime.now()
        score_matrix = lexical_score_matrix(beta_cols, det_cols)
        best_j = np.argmax(score_matrix, axis=1)
        mapper = {beta_cols[i]: det_cols[j] for i, j in enumerate(best_j)}
        det_cols = [mapper[beta_col] for beta_col in beta_cols]
        end_time = datetime.now()
        mapping_time_taken = (end_time - start_time).total_seconds()
        print(f"\nTime taken to map beta columns to detection columns: {mapping_time_taken} seconds\n")

    stream = file_path is not None

    if stream:
        assert delimiter is not None
        return await _stream_process_detection_columns(artifact, file_path, delimiter, index_col_name, beta_cols, det_cols, det_pat, beta_pat)

    sample_data = sample_data.apply(pd.to_numeric, errors="coerce")
    mem_snap("_process_detection_columns:after_numeric_conversion")

    if not det_pat or not det_cols:
        start_time = datetime.now()
        methylation_df = _matrix_shape_check(sample_data[beta_cols])
        end_time = datetime.now()
        no_detection_time_taken = (end_time - start_time).total_seconds()
        print(f"\nTime taken to process data without detection columns: {no_detection_time_taken} seconds\n")
        return methylation_df, artifact

    start_time = datetime.now()
    methylation_df = await asyncio.to_thread(_run_chunked_detection_filter, sample_data, beta_cols, det_cols, det_pat)
    end_time = datetime.now()
    detection_processing_time_taken = (end_time - start_time).total_seconds()
    print(f"\nTime taken to process detection columns (chunked): {detection_processing_time_taken} seconds\n")

    return methylation_df, artifact


async def _stream_process_detection_columns(
    artifact: ArtifactRef,
    file_path: str,
    delimiter: str,
    index_col_name: str | None,
    beta_cols: list[str],
    det_cols: list[str],
    det_pat: re.Pattern | None,
    beta_pat: re.Pattern,
) -> tuple[pd.DataFrame, ArtifactRef]:
    methylation_df = await asyncio.to_thread(
        _run_streamed_chunked_detection_filter,
        file_path,
        delimiter,
        index_col_name,
        beta_cols,
        det_cols,
        det_pat,
    )
    return methylation_df, artifact


def _header_info(file_path: str, delimiter: str) -> tuple[int, list[str]]:
    """Locate the header line of a supplementary file.

    Scans the first 20 lines, skipping comment ("#") and blank lines.

    Args:
        file_path: Path to the data file (may be .gz).
        delimiter: Field delimiter to split the header with.

    Returns:
        A tuple of (n_skip_lines, header_columns) where n_skip_lines is
        the number of physical lines preceding the header.

    Raises:
        ValueError: If no valid header line is found.
    """
    open_func = gzip.open if file_path.endswith(".gz") else open
    with open_func(file_path, "rt") as f:
        for i, line in enumerate(f):
            if i > 20:
                break
            if not line.startswith("#") and not line.strip() == "":
                return i, line.rstrip("\r\n").split(delimiter)
    raise ValueError("Unable to find a valid header line within the first 20 lines of the file.")


def _stream_via_pyarrow(
    file_path: str,
    delimiter: str,
    index_col_name: str,
    stream_cols: list[str],
    consume,
) -> bool:
    """Stream the file through multithreaded pyarrow CSV parsing.

    Reads only the probe-ID, beta, and detection columns as float32
    (string for the ID column), skipping leading comment lines. Any
    parse failure (unsupported quoting, mid-file comments, non-numeric
    junk, ...) is signaled by exception so the caller can fall back to
    the pandas reader.

    Args:
        file_path: Path to the data file (may be .gz).
        delimiter: Field delimiter.
        index_col_name: Name of the probe-ID column.
        stream_cols: Lowercased beta/detection column names to read.
        consume: Callback invoked as consume(chunk_df, first_chunk).

    Returns:
        True when the whole file was consumed via pyarrow.

    Raises:
        Exception: Propagates any pyarrow parse/conversion failure.
    """
    skip_rows, header_cols = _header_info(file_path, delimiter)
    lower_to_raw: dict[str, str] = {}
    for c in header_cols:
        lower_to_raw.setdefault(str(c).lower().strip(), c)

    raw_id = lower_to_raw.get(str(index_col_name).lower().strip())
    if raw_id is None:
        raise ValueError(f"Probe-ID column {index_col_name!r} not found in the file header.")
    raw_stream: list[str] = []
    for c in stream_cols:
        raw = lower_to_raw.get(str(c).lower().strip())
        if raw is None:
            raise ValueError(f"Required column {c!r} not found in the file header.")
        raw_stream.append(raw)

    include = [raw_id] + list(dict.fromkeys(raw_stream))
    col_types: dict[str, pa.DataType] = {raw_id: pa.string()}
    col_types.update({c: pa.float32() for c in raw_stream})

    open_func = gzip.open if file_path.endswith(".gz") else open
    with open_func(file_path, "rb") as fh:
        table = pacsv.read_csv(
            fh,
            read_options=pacsv.ReadOptions(skip_rows=skip_rows),
            parse_options=pacsv.ParseOptions(delimiter=delimiter),
            convert_options=pacsv.ConvertOptions(include_columns=include, column_types=col_types),
        )
        for batch_idx, batch in enumerate(table.to_batches(max_chunksize=DETECTION_CHUNK_SIZE)):
            consume(batch.to_pandas(), batch_idx == 0, coerce=False)
            del batch
    return True


def _index_is_probe_like(index: pd.Index, sample_size: int = 100) -> bool:
    """Return True when a DataFrame index already holds probe IDs.

    Args:
        index: The index to inspect.
        sample_size: How many leading entries to inspect.

    Returns:
        True when the majority of sampled entries start with an Illumina
        probe prefix (cg/ch/rs).
    """
    values = [str(x) for x in index[:sample_size]]
    if not values:
        return False
    matching_count = sum(1 for x in values if x.lower().startswith(PROBE_PREFIXES))
    return matching_count / len(values) > 0.8


def _run_streamed_chunked_detection_filter(
    file_path: str,
    delimiter: str,
    index_col_name: str | None,
    beta_cols: list[str],
    det_cols: list[str],
    det_pat: re.Pattern | None,
) -> pd.DataFrame:
    """Stream a supplementary file in row-chunks and assemble the
    filtered methylation matrix in memory.

    Only the probe-ID, beta, and detection columns are read. Each chunk
    is indexed by the probe-ID column so probe identifiers are preserved
    as the final matrix columns, detection p-values are filtered per
    chunk, and the per-chunk float32 blocks are concatenated with a
    single in-memory concatenation (no temp-file round trip).

    Parsing is attempted first with multithreaded pyarrow CSV reading;
    on any pyarrow limitation the pandas chunked reader is used as a
    fallback, with numeric coercion applied per chunk.

    Args:
        file_path: Path to the data file (may be .gz).
        delimiter: Field delimiter for the CSV file.
        index_col_name: Name of the probe-ID column (None triggers
            auto-detection on the first chunk).
        beta_cols: Beta-value column names (lowercased).
        det_cols: Detection p-value column names aligned to beta_cols
            (lowercased).
        det_pat: Compiled detection pattern (None disables filtering).

    Returns:
        A samples-x-probes DataFrame of filtered beta values with probe
        IDs as columns.
    """
    stream_cols = list(dict.fromkeys(beta_cols + (det_cols if det_pat else [])))
    blocks: list[np.ndarray] = []
    probe_names: list[str] = []
    id_name: str | None = index_col_name

    def _consume(chunk: pd.DataFrame, first_chunk: bool, *, coerce: bool) -> None:
        nonlocal id_name
        if id_name is None and first_chunk:
            for col in chunk.columns[:5]:
                sample_vals = chunk[col].dropna()[:100]
                matching_count = sum(1 for x in sample_vals if isinstance(x, str) and x.lower().startswith("cg"))
                if matching_count / min(100, len(chunk)) > 0.8:
                    id_name = col
                    break
        if id_name is not None:
            if _index_is_probe_like(chunk.index):
                # The reader already indexed the probe-ID column (pandas
                # assigns the first field as the index when the header is
                # one field short). Keep it rather than overwriting it
                # with a column of methylation values.
                pass
            elif id_name in chunk.columns:
                chunk = chunk.set_index(id_name)
            else:
                raise ValueError(
                    f"Probe-ID column {id_name!r} not found in the chunk columns "
                    f"(e.g. {list(chunk.columns[:5])!r}) and the index does not hold probe IDs"
                )
            chunk = chunk[chunk.index.notna()]
            # pandas' comment="#" handling skips mid-file comment lines;
            # drop any that survive pyarrow parsing (which has no
            # comment support) so both paths behave identically.
            chunk = chunk[~chunk.index.astype(str).str.startswith("#")]
        chunk.columns = [str(c).lower().strip() for c in chunk.columns]
        chunk = chunk.reindex(columns=stream_cols)
        if coerce:
            chunk = chunk.apply(pd.to_numeric, errors="coerce")
        blocks.append(_filter_detection_chunk(chunk, beta_cols, det_cols, det_pat))
        probe_names.extend(str(x) for x in chunk.index)

    consumed = False
    if id_name is not None:
        try:
            consumed = _stream_via_pyarrow(file_path, delimiter, id_name, stream_cols, _consume)
        except Exception:
            blocks.clear()
            probe_names.clear()

    if not consumed:
        reader = pd.read_csv(file_path, sep=delimiter, comment="#", chunksize=DETECTION_CHUNK_SIZE)
        for chunk_idx, chunk in enumerate(reader):
            _consume(chunk, chunk_idx == 0, coerce=True)

    methylation_df = _assemble_methylation_matrix(blocks, probe_names, beta_cols)
    gc.collect()
    return methylation_df


async def _process_detection_columns_alt(
    artifact: ArtifactRef, sample_data: pd.DataFrame, config: RunnableConfig, messages: list[AnyMessage]
) -> tuple[pd.DataFrame, ArtifactRef]:
    """Alternative detection-column processing via per-subject pair extraction.

    Resolves column scheme with LLM, then processes each beta/detection
    column pair individually (iterative approach).  Suitable when the
    vectorized approach in _process_detection_columns is not a fit.

    Args:
        artifact: Artifact reference for the sample data file.
        sample_data: Raw methylation DataFrame.
        config: LangChain runnable config providing LLM dependencies.
        messages: Prior conversation messages for context.

    Returns:
        A tuple of (filtered_methylation_df, column_scheme_artifact).

    Raises:
        ValueError: If the column scheme cannot be resolved.
    """
    column_scheme, artifact = await _get_column_scheme(artifact, sample_data, config)
    if all(s.status in ["error", "missing"] for s in [column_scheme.beta_column, column_scheme.detection_column]):
        raise ValueError(
            f"Unable to determine column scheme for dataset {artifact.accession_code} "
            f"with artifact {artifact.path}. "
            f"Beta column notes: {getattr(column_scheme.beta_column, 'notes', 'N/A')}, "
            f"Detection column notes: {getattr(column_scheme.detection_column, 'notes', 'N/A')}"
        )

    beta_pattern = (
        re.compile(column_scheme.beta_column.pattern, re.IGNORECASE)  # ty: ignore[no-matching-overload]
        if column_scheme.beta_column.status == "resolved"
        else None
    )
    beta_columns = [idx for idx, col in enumerate(sample_data.columns) if beta_pattern.search(col)]  # ty: ignore[unresolved-attribute]

    detection_pattern = (
        re.compile(column_scheme.detection_column.pattern, re.IGNORECASE)  # ty: ignore[no-matching-overload]
        if column_scheme.detection_column.status == "resolved"
        else None
    )
    detection_columns = [idx for idx, col in enumerate(sample_data.columns) if detection_pattern and detection_pattern.search(col)]

    if not beta_pattern:
        return pd.DataFrame(), artifact
    elif not detection_pattern:
        methylation_df = _matrix_shape_check(sample_data)
        return methylation_df, artifact

    paired_columns = [
        [sample_data.columns.tolist()[beta_col], sample_data.columns.tolist()[detection_col]]
        for beta_col, detection_col in zip(beta_columns, detection_columns, strict=True)
    ]
    methylation_rows = []
    methylation_columns = []
    for pair in paired_columns:
        data = sample_data[pair].copy()
        subject_name = pair[0].strip()
        data.rename(columns={pair[0]: "Value", pair[1]: "Detection_Pval"}, inplace=True)
        data["ID_REF"] = data.index
        data["Detection_Pval"] = pd.to_numeric(data["Detection_Pval"], errors="coerce")
        data["Value"] = pd.to_numeric(data["Value"], errors="coerce")
        if data["Value"].equals(data["Detection_Pval"]):
            data["Detection_Pval"] = 0.0
        data = data[data["Detection_Pval"] < 0.05]

        methylation_rows.append([subject_name] + data["Value"].tolist())
        methylation_columns.append(["Sample"] + data["ID_REF"].tolist())

    methylation_df = _merge_to_dataframe(methylation_rows, methylation_columns, index_col="Sample")
    return methylation_df, artifact


def _matrix_shape_check(sample_data: pd.DataFrame) -> pd.DataFrame:
    """Ensure CpG probes are columns and samples are rows.

    Detects whether CpG probes reside on the index or columns axis,
    then transposes if necessary to produce a sample-x-CpG layout.
    Only rows/columns starting with "cg" (case-insensitive) are kept.

    Args:
        sample_data: A methylation DataFrame.

    Returns:
        A DataFrame with samples as rows and CpG probes as columns.
    """
    data_shape = _check_for_cpg_probes(sample_data)

    if data_shape["rows"]:
        mask = sample_data.index.str.lower().str.startswith("cg", na=False)
        cpg_rows = sample_data.index[mask].sort_values()
        return sample_data.loc[cpg_rows].T

    mask = sample_data.columns.str.lower().str.startswith("cg", na=False)
    cpg_cols = sample_data.columns[mask].sort_values()
    return sample_data.loc[:, cpg_cols]


def _identify_delimiter(first_line: str) -> str:
    """Detect the field delimiter from a header line.

    Checks for tab, comma, or space in order of precedence.

    Args:
        first_line: The first non-comment, non-empty line of the file.

    Returns:
        The delimiter character ("\t", ",", or " ").

    Raises:
        ValueError: If none of the expected delimiters is found.
    """
    if "\t" in first_line:
        return "\t"
    elif "," in first_line:
        return ","
    elif " " in first_line:
        return " "
    else:
        raise ValueError("Unable to identify delimiter. Expected tab, comma, or space.")


def _detect_short_header(open_func, file_path: str, delimiter: str, first_line: str) -> bool:
    """Detect files whose header is missing the probe-ID column name.

    Some GEO methylation exports have one fewer header field than data
    rows: the probe-ID column has no name, so the header is shifted left
    relative to the data (e.g. GSE134379's supplementary files). Reading
    such files with index_col=False silently misaligns every column;
    reading them with index_col=0 keeps all fields aligned.

    Args:
        open_func: Function to open the file (gzip.open or open).
        file_path: Path to the data file.
        delimiter: The detected field delimiter.
        first_line: The header line (first non-comment, non-empty line).

    Returns:
        True when the first data row has exactly one field more than the
        header and its first field looks like a probe ID.
    """
    n_header_fields = len(first_line.rstrip("\r\n").split(delimiter))
    data_line: str | None = None
    with open_func(file_path, "rt") as f:
        header_skipped = False
        for line in f:
            if line.startswith("#") or line.strip() == "":
                continue
            if not header_skipped:
                header_skipped = True
                continue
            data_line = line
            break
    if data_line is None:
        return False
    data_fields = data_line.rstrip("\r\n").split(delimiter)
    if len(data_fields) != n_header_fields + 1:
        return False
    first_field = data_fields[0].strip()
    return first_field.lower().startswith(PROBE_PREFIXES)


def _read_sample_data_light(file_path: str) -> tuple[pd.DataFrame, str, str | None]:
    """Read a lightweight sample of a supplementary file for column layout detection.

    Reads only enough rows to determine column structure, avoiding
    allocating the full file. Returns the sample DataFrame, detected
    delimiter, and index column name (if one was set).

    Args:
        file_path: Path to the data file (may be .gz).

    Returns:
        A tuple of (sample_df, delimiter, index_col_name_or_None).
    """
    if file_path.endswith(".gz"):
        open_func = gzip.open
    else:
        open_func = open
    with open_func(file_path, "rt") as f:
        first_line = ""
        counter = 0
        for line in f:
            counter += 1
            if not line.startswith("#") and not line.strip() == "":
                first_line = line
                break
            if counter > 20:
                raise ValueError("Unable to find a valid header line within the first 20 lines of the file.")
    delimiter = _identify_delimiter(first_line)

    # Short-header files (header missing the probe-ID column name) must be
    # read with index_col=0 so the probe IDs become the index and the
    # columns stay correctly aligned with their header names.
    short_header = _detect_short_header(open_func, file_path, delimiter, first_line)

    n_header_cols = len(first_line.strip().split(delimiter))
    nrows = 2000 if n_header_cols < 5000 else 20

    sample_data = pd.read_csv(file_path, sep=delimiter, comment="#", nrows=nrows, index_col=0 if short_header else False)
    index_col_name = None
    for col in sample_data.columns.tolist()[:5]:
        matching_cols = [x for x in sample_data[col].tolist() if str(x).startswith("cg")]
        if len(matching_cols) / sample_data.shape[0] > 0.9:
            sample_data = sample_data.set_index(col)
            sample_data = sample_data[~sample_data.index.isna()]
            index_col_name = col
            break
    sample_data.columns = [x.lower().strip() for x in sample_data.columns.tolist()]
    return sample_data, delimiter, index_col_name


def _read_sample_data(file_path: str) -> pd.DataFrame:
    """Read a supplementary methylation data file into a DataFrame.

    Handles gzipped files.  Auto-detects the delimiter, skips comment
    lines (starting with "#"), and attempts to set the index to the
    first column containing mostly "cg"-prefixed values.

    Args:
        file_path: Path to the data file (may be .gz).

    Returns:
        A DataFrame with cleaned, lowercased column names.

    Raises:
        ValueError: If no valid header line is found within the first
            20 lines of the file.
    """
    if file_path.endswith(".gz"):
        open_func = gzip.open
    else:
        open_func = open
    with open_func(file_path, "rt") as f:
        first_line = ""
        counter = 0
        for line in f:
            counter += 1
            if not line.startswith("#") and not line.strip() == "":
                first_line = line
                break
            if counter > 20:
                raise ValueError("Unable to find a valid header line within the first 20 lines of the file.")
    delimiter = _identify_delimiter(first_line)
    short_header = _detect_short_header(open_func, file_path, delimiter, first_line)
    sample_data = pd.read_csv(file_path, sep=delimiter, comment="#", index_col=0 if short_header else False)
    for col in sample_data.columns.tolist()[:5]:
        matching_cols = [x for x in sample_data[col].tolist() if str(x).startswith("cg")]
        if len(matching_cols) / sample_data.shape[0] > 0.9:
            sample_data = sample_data.set_index(col)
            sample_data = sample_data[~sample_data.index.isna()]
            break
    sample_data.columns = [x.lower().strip() for x in sample_data.columns.tolist()]
    return sample_data


def _generate_data_samples(sample_data: pd.DataFrame, seed: int = 0) -> tuple[str, pd.DataFrame]:
    """Generate a random column subset for LLM prompts.

    Samples up to 15 columns with a reproducible seed and returns both
    a markdown table (for prompts) and the sampled DataFrame.

    Args:
        sample_data: The full methylation DataFrame.
        seed: Random seed for reproducible column selection.

    Returns:
        A tuple of (markdown_string, sampled_dataframe).
    """
    rng = np.random.default_rng(seed)
    n_cols = sample_data.shape[1]
    k = min(15, n_cols)
    idx = rng.choice(n_cols, size=k, replace=False)
    sampled_columns = sample_data.columns[idx]
    sample_data_markdown = sample_data[sampled_columns].head(5).to_markdown(index=False)
    return sample_data_markdown, sample_data[sampled_columns].copy()


def _pattern_health(
    beta_pattern: str | None,
    detection_pattern: str | None,
    columns: list[str],
) -> dict[str, Any]:
    """Evaluate pattern coverage over the full column list.

    Computes beta/detection matches, their overlap, and the columns
    that neither pattern explains. This replaces draw-based
    verification, which could not distinguish expected detection
    columns from genuinely unexplained ones.

    Args:
        beta_pattern: Beta column regex pattern (may be None).
        detection_pattern: Detection column regex pattern (may be None).
        columns: The full list of column names.

    Returns:
        A dict with keys "beta_matched" (set), "det_matched" (set),
        "overlap" (set), "unexplained" (sorted list), and
        "unexplained_rate" (float).
    """
    beta_matched: set[str] = set()
    det_matched: set[str] = set()
    if beta_pattern:
        beta_re = re.compile(beta_pattern, re.IGNORECASE)
        beta_matched = {c for c in columns if beta_re.search(c)}
    if detection_pattern:
        det_re = re.compile(detection_pattern, re.IGNORECASE)
        det_matched = {c for c in columns if det_re.search(c)}
    explained = beta_matched | det_matched
    unexplained = sorted(c for c in columns if c not in explained)
    return {
        "beta_matched": beta_matched,
        "det_matched": det_matched,
        "overlap": beta_matched & det_matched,
        "unexplained": unexplained,
        "unexplained_rate": len(unexplained) / len(columns) if columns else 0.0,
    }


def _check_pattern_performance(pattern: str | None, columns: list[str]) -> tuple[set, set]:
    """Evaluate a regex pattern against a list of column names.

    Args:
        pattern: A regex pattern string (may be empty/None).
        columns: Column names to test the pattern against.

    Returns:
        A tuple of (matching_columns_set, missing_columns_set).
    """
    if not pattern:
        return set(), set(columns)
    regex = re.compile(pattern, re.IGNORECASE)
    matching_cols = [col for col in sorted(columns) if regex.search(col)]
    missing_cols = [col for col in sorted(columns) if col not in matching_cols]
    return set(matching_cols), set(missing_cols)


def _check_pattern_performance_change(
    prev_beta_pattern: str,
    prev_detection_pattern: str | None,
    current_beta_pattern: str,
    current_detection_pattern: str | None,
    columns: list[str],
) -> bool:
    """Check if pattern refinement changed what was matched.

    Compares the sets of matching/missing columns for both beta and
    detection patterns between two attempts.

    Args:
        prev_beta_pattern: Previous beta column regex pattern.
        prev_detection_pattern: Previous detection column regex pattern
            (may be None).
        current_beta_pattern: Current beta column regex pattern.
        current_detection_pattern: Current detection column regex
            pattern (may be None).
        columns: The full list of column names.

    Returns:
        True if both beta and detection matching/missing sets are
        identical between attempts.
    """
    # Beta pattern performance
    prev_beta_matching_cols, prev_beta_missing_cols = _check_pattern_performance(prev_beta_pattern, columns)
    current_beta_matching_cols, current_beta_missing_cols = _check_pattern_performance(current_beta_pattern, columns)
    # Detection pattern performance (if applicable)
    prev_detection_matching_cols, prev_detection_missing_cols = _check_pattern_performance(
        prev_detection_pattern,
        columns,
    )
    current_detection_matching_cols, current_detection_missing_cols = _check_pattern_performance(
        current_detection_pattern,
        columns,
    )

    return (
        (prev_beta_matching_cols == current_beta_matching_cols)
        and (prev_beta_missing_cols == current_beta_missing_cols)
        and (prev_detection_matching_cols == current_detection_matching_cols)
        and (prev_detection_missing_cols == current_detection_missing_cols)
    )


def _column_scheme_artifact_ref(artifact: ArtifactRef, column_scheme_path: str) -> ArtifactRef:
    """Build the column-scheme ArtifactRef for a JSON on disk."""
    return ArtifactRef.model_validate(
        {
            "accession_code": artifact.accession_code,
            "path": column_scheme_path,
            "kind": "supplementary_file_methylation_data_column_scheme",
            "sha256": compute_sha256(column_scheme_path, is_path=True),
            "bytes": os.path.getsize(column_scheme_path),
            "created_at": datetime.now(UTC).isoformat(),
        }
    )


def _load_cached_column_scheme(
    scheme_path: str,
    model: str | None,
    provider: str | None,
    artifact_sha256: str | None,
) -> SampleDataResolution | None:
    """Load a cached column scheme matching the current LLM and artifact.

    Reuse is model-scoped: a cached scheme is honored only when the
    model and provider recorded in its ``_meta`` block match the
    current LLM configuration and the source artifact's sha256 is
    unchanged. Returns None on any mismatch or parse failure.

    Args:
        scheme_path: Path to the cached scheme JSON.
        model: Current LLM model name.
        provider: Current LLM provider name.
        artifact_sha256: sha256 of the source supplementary file (None
            disables reuse since the source cannot be verified).

    Returns:
        A validated SampleDataResolution, or None when no valid
        matching cache entry exists.
    """
    try:
        with open(scheme_path, encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    meta = payload.get("_meta") or {}
    if meta.get("model") != model or meta.get("provider") != provider:
        return None
    if meta.get("artifact_sha256") != artifact_sha256:
        return None
    try:
        scheme = SampleDataResolution.model_validate({"beta_column": payload["beta_column"], "detection_column": payload["detection_column"]})
    except (KeyError, ValidationError):
        return None
    if scheme.beta_column.status != "resolved":
        return None
    return scheme


async def _get_column_scheme(
    artifact: ArtifactRef,
    sample_data: pd.DataFrame,
    config: RunnableConfig,
    messages: list[AIMessage] | None = None,
    count=0,
    prohibited_patterns: list[str] | None = None,
    prev_beta_pattern: str | None = None,
    prev_detection_pattern: str | None = None,
) -> tuple[SampleDataResolution, ArtifactRef]:
    """Resolve beta/detection column patterns via LLM with iterative refinement.

    Sends sampled column data to the deterministic LLM for structured
    column scheme inference.  Retries on timeout or validation errors,
    and refines patterns across up to 3 correction attempts.  Refinement
    is triggered by full-column verification (pattern coverage, overlap,
    and unexplained-column rate) rather than sampled-column checks.  The
    final scheme is persisted as a JSON artifact with model provenance.

    When ``reuse_column_schemes`` is enabled in the LLM config and a
    scheme JSON produced by the same model/provider for the same
    artifact sha256 already exists, it is reused without calling the
    LLM (disabled by default).

    Args:
        artifact: Artifact reference for the sample data file.
        sample_data: Raw methylation DataFrame.
        config: LangChain runnable config providing LLM dependencies.
        messages: Accumulated conversation messages (used for
            correction attempts).
        count: Current attempt number (0-indexed, max 3 refinement
            attempts).
        prohibited_patterns: Patterns to instruct the LLM to avoid.
        prev_beta_pattern: Previous attempt's beta pattern for
            convergence detection.
        prev_detection_pattern: Previous attempt's detection pattern
            for convergence detection.

    Returns:
        A tuple of (resolved_column_scheme, scheme_artifact_ref).

    Raises:
        ValueError: If the LLM fails to produce a valid scheme after
            all retries.
    """
    deps: Deps = config["configurable"]["deps"]
    llm = deps.llm
    provenance = deps.get_provenance(config["configurable"]["thread_id"]) if deps else None
    llm_cfg = getattr(llm, "config", None)
    schema_str = _schema_name(ForcedSampleDataResolution)

    if count == 0 and not messages and llm_cfg is not None and getattr(llm_cfg, "reuse_column_schemes", False):
        column_scheme_path = os.path.splitext(artifact.path)[0] + ".json"
        cached_scheme = _load_cached_column_scheme(
            column_scheme_path,
            getattr(llm_cfg, "model", None),
            getattr(llm_cfg, "provider", None),
            artifact.sha256,
        )
        if cached_scheme is not None:
            print(
                f"\nReusing cached column scheme for artifact {artifact.path} "
                f"(model={getattr(llm_cfg, 'model', None)}, provider={getattr(llm_cfg, 'provider', None)})"
            )
            return cached_scheme, _column_scheme_artifact_ref(artifact, column_scheme_path)

    print(f"\nGetting column scheme for artifact {artifact.path} with accession code {artifact.accession_code}, attempt {count + 1}")
    sample_data_markdown, _ = _generate_data_samples(sample_data, seed=count)
    example_one_data_markdown, example_one_answer = generate_column_interpretation_examples()
    example_two_data_markdown, example_two_answer = generate_column_interpretation_examples(alt=True)
    example_three_data_markdown, example_three_answer = generate_column_interpretation_examples_no_detection()

    if not messages:
        message = generate_infer_methylation_data_column_scheme_prompt(
            example_one_query=example_one_data_markdown,
            example_one_response=json.dumps(example_one_answer, indent=2, ensure_ascii=False),
            example_two_query=example_two_data_markdown,
            example_two_response=json.dumps(example_two_answer, indent=2, ensure_ascii=False),
            example_three_query=example_three_data_markdown,
            example_three_response=json.dumps(example_three_answer, indent=2, ensure_ascii=False),
            prohibit_patterns=len(prohibited_patterns) > 0 if prohibited_patterns else False,
            prohibited_patterns=", ".join([f"`{p}`" for p in prohibited_patterns]) if prohibited_patterns else None,
            json_schema=ForcedSampleDataResolution.model_json_schema(),
        )

        system_message = SystemMessage(
            id=uuid.uuid4().hex,
            content=message,
            additional_kwargs={
                "created_at": datetime.now(UTC).isoformat(),
            },
        )
        human_message = HumanMessage(
            id=uuid.uuid4().hex,
            content=f"Please find the resolution for the following DNA methylation data:\n{sample_data_markdown}",
            additional_kwargs={
                "created_at": datetime.now(UTC).isoformat(),
            },
        )
        messages = [system_message, human_message]  # type: ignore

    retry_limit = GLOBAL_RETRY_LIMIT
    retries = 0
    step_name = "_get_column_scheme"
    resolved: Any = None
    while retries < retry_limit:
        prompt_sha = _message_sha256(messages)  # ty: ignore
        msg_count = _message_count(messages)  # ty: ignore
        if provenance is not None:
            provenance.emit_prompt_rendered(
                template_name="_get_column_scheme",
                template_path="",
                rendered_sha256=prompt_sha,
                rendered_preview=_render_preview(messages),  # ty: ignore
                accession_code=getattr(artifact, "accession_code", None),
                step=step_name,
            )
            provenance.emit_llm_request_started(
                model=getattr(llm_cfg, "model", None) if llm_cfg else None,
                provider=getattr(llm_cfg, "provider", None) if llm_cfg else None,
                temperature=getattr(llm_cfg, "temperature", None) if llm_cfg else None,
                top_p=getattr(llm_cfg, "top_p", None) if llm_cfg else None,
                top_k=getattr(llm_cfg, "top_k", None) if llm_cfg else None,
                attempt=retries + 1,
                message_count=msg_count,
                structured_output_schema=schema_str,
                prompt_sha256=prompt_sha,
                accession_code=getattr(artifact, "accession_code", None),
                step=step_name,
            )
        start = time.perf_counter()
        try:
            resolved = await asyncio.wait_for(
                llm.acall_structured(messages, ForcedSampleDataResolution),
                timeout=CALL_TIMEOUT,
            )
            latency_ms = (time.perf_counter() - start) * 1000
            if provenance is not None:
                provenance.emit_llm_response_received(
                    latency_ms=latency_ms,
                    output_schema=schema_str,
                    parsed_success=True,
                    attempt=retries + 1,
                    accession_code=getattr(artifact, "accession_code", None),
                    step=step_name,
                )
                token_usage = _extract_token_usage(resolved)
                if token_usage is not None:
                    provenance.emit_llm_token_usage(
                        prompt_tokens=token_usage["prompt_tokens"],
                        completion_tokens=token_usage["completion_tokens"],
                        total_tokens=token_usage["total_tokens"],
                        accession_code=getattr(artifact, "accession_code", None),
                        step=step_name,
                    )
            break
        except TimeoutError:
            latency_ms = (time.perf_counter() - start) * 1000
            if provenance is not None:
                provenance.emit_llm_response_received(
                    latency_ms=latency_ms,
                    output_schema=schema_str,
                    parsed_success=False,
                    attempt=retries + 1,
                    accession_code=getattr(artifact, "accession_code", None),
                    step=step_name,
                )
                provenance.emit_retry_scheduled(
                    error_type="TimeoutError",
                    error_message="Column scheme resolution timed out",
                    retry_count=retries + 1,
                    retry_limit=retry_limit,
                    step=step_name,
                )
            retries += 1
            continue
        except ResponseError as e:
            latency_ms = (time.perf_counter() - start) * 1000
            if provenance is not None:
                provenance.emit_llm_response_received(
                    latency_ms=latency_ms,
                    output_schema=schema_str,
                    parsed_success=False,
                    attempt=retries + 1,
                    accession_code=getattr(artifact, "accession_code", None),
                    step=step_name,
                )
                provenance.emit_retry_scheduled(
                    error_type="ResponseError",
                    error_message=str(e)[:500],
                    retry_count=retries + 1,
                    retry_limit=retry_limit,
                    step=step_name,
                )
            retries += 1
            continue
        except ValidationError as e:
            latency_ms = (time.perf_counter() - start) * 1000
            if provenance is not None:
                provenance.emit_llm_response_received(
                    latency_ms=latency_ms,
                    output_schema=schema_str,
                    parsed_success=False,
                    attempt=retries + 1,
                    accession_code=getattr(artifact, "accession_code", None),
                    step=step_name,
                )
                provenance.emit_error_raised(
                    error_type="ValidationError",
                    error_message=str(e)[:500],
                    error_code=LLM_VALIDATION_FAILURE,
                    step=step_name,
                )
            resolved = SampleDataResolution(
                beta_column={"status": "error", "notes": [f"Validation error for beta column extraction: {e}"]},  # type: ignore
                detection_column={  # type: ignore
                    "status": "error",
                    "notes": [f"Validation error for detection column extraction: {e}"],
                },
            )
            break
        except Exception as e:
            latency_ms = (time.perf_counter() - start) * 1000
            if provenance is not None:
                provenance.emit_llm_response_received(
                    latency_ms=latency_ms,
                    output_schema=schema_str,
                    parsed_success=False,
                    attempt=retries + 1,
                    accession_code=getattr(artifact, "accession_code", None),
                    step=step_name,
                )
                provenance.emit_retry_scheduled(
                    error_type=type(e).__name__,
                    error_message=str(e)[:500],
                    retry_count=retries + 1,
                    retry_limit=retry_limit,
                    step=step_name,
                )
            retries += 1
            continue

    if resolved is None:
        raise ValueError(f"Column scheme resolution failed after {retry_limit} retries for artifact {artifact.path}")

    new_sample_data_markdown, new_columns = _generate_data_samples(sample_data, seed=count + 1)
    all_columns = sample_data.columns.tolist()
    resolved_detection_pattern = resolved.detection_column.pattern if resolved.detection_column.status == "resolved" else None

    if prev_beta_pattern or prev_detection_pattern:
        if _check_pattern_performance_change(
            prev_beta_pattern,  # type: ignore
            prev_detection_pattern,
            resolved.beta_column.pattern,  # type: ignore
            resolved_detection_pattern,
            all_columns,
        ):
            count = 4

    # Otherwise, if we are under the retry limit, try to fix
    if count < 3:
        agent_message = AIMessage(
            id=uuid.uuid4().hex,
            content=f"Attempt {count} resolution:\n {resolved.model_dump()}",
            additional_kwargs={
                "created_at": datetime.now(UTC).isoformat(),
            },
        )

        health = _pattern_health(resolved.beta_column.pattern, resolved_detection_pattern, all_columns)
        beta_matched = sorted(health["beta_matched"])
        det_matched = sorted(health["det_matched"])
        unexplained = health["unexplained"]
        overlap = sorted(health["overlap"])

        print(f"\nBeta pattern {resolved.beta_column.pattern!r} matched {len(beta_matched)}/{len(all_columns)} columns (e.g. {beta_matched[:5]})")
        print(f"\nDetection pattern {resolved_detection_pattern!r} matched {len(det_matched)}/{len(all_columns)} columns (e.g. {det_matched[:5]})")
        if overlap:
            print(f"\nWARNING: beta and detection patterns both match {len(overlap)} columns (e.g. {overlap[:5]})")
        if unexplained:
            print(
                f"\n{len(unexplained)}/{len(all_columns)} columns ({health['unexplained_rate']:.1%}) match neither pattern (e.g. {unexplained[:5]})"
            )

        # Cases: no beta coverage, patterns colliding, or genuinely
        # unexplained columns beyond the threshold. Detection columns
        # failing the beta pattern are expected and do not trigger a
        # refinement on their own.
        complete_failure = len(beta_matched) == 0
        pattern_overlap = len(overlap) > 0
        excessive_unexplained = health["unexplained_rate"] > UNEXPLAINED_RATE_THRESHOLD

        if complete_failure or pattern_overlap or excessive_unexplained:
            # Keep the correction prompt small: draw-based views plus a
            # bounded sample of the unexplained columns.
            draw_columns = new_columns.columns.tolist()
            draw_beta = [col for col in draw_columns if col in health["beta_matched"]]
            draw_det = [col for col in draw_columns if col in health["det_matched"]]
            draw_not_det = [col for col in draw_columns if col not in health["det_matched"]]

            if unexplained:
                unexplained_text = ", ".join(unexplained[:15])
                suffix = f"{len(unexplained)} of {len(all_columns)} columns in the full dataset are unexplained"
                unexplained_text += f", and {len(unexplained) - 15} more (in total {suffix})" if len(unexplained) > 15 else f" ({suffix})"
            else:
                unexplained_text = "N/A, all columns were identified as being `beta_column`s or detection columns."

            base_prompt = generate_infer_methylation_data_column_scheme_alt_prompt(
                model_response=json.dumps(resolved.model_dump(), indent=2, ensure_ascii=False),
                sample_data=new_sample_data_markdown,
                random_column=draw_columns[0] if draw_columns else "N/A",
                beta_pattern=resolved.beta_column.pattern,
                beta_columns=", ".join(draw_beta)
                if draw_beta
                else ("N/A, because your pattern failed to match any columns." if complete_failure else ", ".join(beta_matched[:15])),
                not_beta_columns=unexplained_text,
                detection_pattern=resolved_detection_pattern
                if resolved_detection_pattern
                else "N/A, because you don't believe there are any detection columns.",
                detection_column=", ".join(draw_det if draw_det else det_matched[:15])
                if (draw_det or det_matched)
                else "N/A, because you don't believe there are any detection columns.",
                not_detection_columns=", ".join(draw_not_det) if draw_not_det else "N/A, because you don't believe there are any detection columns.",
                json_schema=ForcedSampleDataResolution.model_json_schema(),
            )
            correction_message = HumanMessage(
                id=uuid.uuid4().hex,
                content=base_prompt,
                additional_kwargs={"created_at": datetime.now(UTC).isoformat()},
            )
            return await _get_column_scheme(
                artifact,
                sample_data,
                config,
                messages=messages + [agent_message, correction_message],  # type: ignore
                count=count + 1,
                prev_beta_pattern=resolved.beta_column.pattern,
                prev_detection_pattern=resolved_detection_pattern,
            )

    column_scheme_path = os.path.splitext(artifact.path)[0] + ".json"
    scheme_payload = {
        "_meta": {
            "model": getattr(llm_cfg, "model", None) if llm_cfg else None,
            "provider": getattr(llm_cfg, "provider", None) if llm_cfg else None,
            "artifact_sha256": artifact.sha256,
            "resolved_at": datetime.now(UTC).isoformat(),
        },
        **resolved.model_dump(),
    }
    with open(column_scheme_path, "w", encoding="utf-8") as f:
        json.dump(scheme_payload, f, ensure_ascii=False, indent=2)
    column_scheme_artifact = _column_scheme_artifact_ref(artifact, column_scheme_path)

    return resolved, column_scheme_artifact


def _read_and_shape_sample_data(file_path: str) -> pd.DataFrame:
    sample_data = _read_sample_data(file_path)
    df = _matrix_shape_check(sample_data)
    return df.astype(np.float32)


def _finalize_formatted_artifact(
    df: pd.DataFrame,
    methylation_dataframe_output_path: str,
    return_dict: dict[str, Any],
    accession_code: str,
    artifact: ArtifactRef,
    config: RunnableConfig,
) -> dict[str, Any]:
    validate_methylation_probe_columns(df.columns)
    write_feather(df, methylation_dataframe_output_path, index_name="subject_id")
    mem_snap(f"format_individual:after_write {accession_code}")
    del df
    trim_heap(f"format_individual:trimmed {accession_code}")
    methylation_artifact = ArtifactRef.model_validate(
        {
            "accession_code": accession_code,
            "path": methylation_dataframe_output_path,
            "kind": "supplementary_file_methylation_data_formatted",
            "sha256": compute_sha256(methylation_dataframe_output_path, is_path=True),
            "bytes": os.path.getsize(methylation_dataframe_output_path),
            "created_at": datetime.now(UTC).isoformat(),
        }
    )

    return_dict["config"]["artifacts"] = consolidate_artifacts(
        [ArtifactRef.model_validate(a) for a in return_dict["config"]["artifacts"]], [methylation_artifact]
    )
    return_dict["datasets"][accession_code]["supplementary_data"][artifact.sha256] = "running"

    deps_init = config["configurable"].get("deps")
    if deps_init is not None and getattr(deps_init, "provenance", None) is not None:
        provenance = deps_init.get_provenance(config["configurable"]["thread_id"])
        if provenance is not None:
            provenance.emit_artifact_written(
                artifact_kind=methylation_artifact.kind,
                artifact_path=methylation_artifact.path,
                artifact_sha256=methylation_artifact.sha256,
                artifact_bytes=methylation_artifact.bytes,
                accession_code=accession_code,
                step="format_supplementary_data",
            )

    return return_dict


async def format_individual_methylation_data(
    accession_code: str,
    return_dict: dict[str, Any],
    config: RunnableConfig,
    artifact: ArtifactRef,
    messages: list[AnyMessage],
) -> dict[str, Any]:
    """Format a single supplementary methylation data file.

    Reads raw data, processes detection columns if present, shapes the
    matrix, and writes a Feather file.  Updates the return dict with
    the new artifact and marks the dataset as running.

    Args:
        accession_code: GEO accession identifier.
        return_dict: Mutable result dict with "config" and "datasets"
            keys.
        config: LangChain runnable config providing LLM dependencies.
        artifact: Artifact reference for the raw data file.
        messages: Prior conversation messages for context.

    Returns:
        The updated return_dict with the formatted methylation artifact
        appended and supplementary_data state marked.
    """
    methylation_dataframe_output_path = f"{os.path.splitext(artifact.path)[0]}_proc.feather"

    mem_snap(f"format_individual:before_read {accession_code}")
    sample_data, delimiter, index_col_name = _read_sample_data_light(artifact.path)
    has_detection = _check_for_detection_columns(sample_data)
    mem_snap(f"format_individual:after_read {accession_code}")
    if has_detection:
        df, _ = await _process_detection_columns(
            artifact,
            sample_data,
            config,
            messages,
            file_path=artifact.path,
            delimiter=delimiter,
            index_col_name=index_col_name,
        )
    else:
        df = await asyncio.to_thread(_read_and_shape_sample_data, artifact.path)
    mem_snap(f"format_individual:after_detection {accession_code}")

    return await asyncio.to_thread(
        _finalize_formatted_artifact,
        df,
        methylation_dataframe_output_path,
        return_dict,
        accession_code,
        artifact,
        config,
    )


def generate_lexical_features(name: str) -> LexFeat:
    """Tokenize and normalize a column name into lexical features.

    Splits on camelCase boundaries, separators, and alphanumeric
    transitions, then partitions tokens into numeric and word groups.

    Args:
        name: A raw column or sample identifier string.

    Returns:
        A LexFeat named tuple with raw, normalized, token, numeric, and
        word representations.
    """
    CAMEL_RE = re.compile(r"(?<=[a-z])(?=[A-Z])")
    SEP_RE = re.compile(r"[_\-/]+")
    NON_ALNUM_RE = re.compile(r"[^a-zA-Z0-9\s]+")
    WS_RE = re.compile(r"\s+")

    NUM_RE = re.compile(r"^\d+$")

    ALNUM_BOUND_RE = re.compile(r"(?<=\D)(?=\d)|(?<=\d)(?=\D)")

    def normalize_text(s: str) -> str:
        s = s.strip()
        s = CAMEL_RE.sub(" ", s)
        s = SEP_RE.sub(" ", s)
        s = ALNUM_BOUND_RE.sub(" ", s)  # <-- ADD THIS
        s = NON_ALNUM_RE.sub(" ", s)
        s = WS_RE.sub(" ", s)
        return s.lower().strip()

    def tokenize(s: str) -> list[str]:
        # Keep numbers as tokens
        t = normalize_text(s).split()
        return t

    def featurize(name: str) -> LexFeat:
        if not isinstance(name, str):
            print(f"Warning: {name} is not a string.")
        norm = normalize_text(name)
        toks = tokenize(name)
        nums = tuple([t for t in toks if NUM_RE.match(t)])
        words = tuple([t for t in toks if not NUM_RE.match(t)])
        return LexFeat(raw=name, norm=norm, tokens=tuple(toks), nums=nums, words=words)

    return featurize(name)


def build_vocab(featsA: list[LexFeat], featsB: list[LexFeat], attr: str) -> dict[str, int]:
    """Build a vocabulary index from a lexical feature attribute.

    Scans the given attribute (e.g. "words" or "nums") across both
    feature lists and assigns a unique integer index to each token.

    Args:
        featsA: Lexical features from the first string list.
        featsB: Lexical features from the second string list.
        attr: The LexFeat attribute to index (e.g. "words", "nums").

    Returns:
        A dict mapping each unique token to its integer index.
    """
    vocab: dict[str, int] = {}
    for f in featsA:
        for t in set(getattr(f, attr)):
            if t not in vocab:
                vocab[t] = len(vocab)
    for f in featsB:
        for t in set(getattr(f, attr)):
            if t not in vocab:
                vocab[t] = len(vocab)
    return vocab


def incidence_matrix(feats: list[LexFeat], vocab: dict[str, int], attr: str) -> np.ndarray:
    """Build a binary incidence matrix for a lexical feature attribute.

    Each row corresponds to a feature and each column to a vocabulary
    token; the entry is 1 if the token is present in that feature.

    Args:
        feats: Lexical features to encode.
        vocab: Token-to-index mapping.
        attr: The LexFeat attribute to use (e.g. "words", "nums").

    Returns:
        A (len(feats), len(vocab)) uint8 binary matrix.
    """
    X = np.zeros((len(feats), len(vocab)), dtype=np.uint8)
    for i, f in enumerate(feats):
        for t in set(getattr(f, attr)):
            X[i, vocab[t]] = 1
    return X


def jaccard_matrix(A_bin: np.ndarray, B_bin: np.ndarray) -> np.ndarray:
    """
    A_bin: (N, V) {0,1}
    B_bin: (M, V) {0,1}
    Returns: (N, M) float32 Jaccard
    """
    # Intersection counts via dot product (N,M)
    inter = (A_bin.astype(np.int16) @ B_bin.astype(np.int16).T).astype(np.float32)

    a_sum = A_bin.sum(axis=1, dtype=np.int16).astype(np.float32)[:, None]  # (N,1)
    b_sum = B_bin.sum(axis=1, dtype=np.int16).astype(np.float32)[None, :]  # (1,M)

    union = a_sum + b_sum - inter  # (N,M)
    # If both empty sets => define Jaccard as 1.0 (matches your earlier behavior)
    out = np.where(union > 0, inter / union, 1.0).astype(np.float32)
    return out


def number_compatibility_matrix(A_nums_bin: np.ndarray, B_nums_bin: np.ndarray) -> np.ndarray:
    """
    Implements:
      if neither has numbers -> 1.0
      if only one has numbers -> 0.6
      if both have numbers -> overlap/union (Jaccard on nums)
    """
    inter = (A_nums_bin.astype(np.int16) @ B_nums_bin.astype(np.int16).T).astype(np.float32)
    a_sum = A_nums_bin.sum(axis=1, dtype=np.int16).astype(np.float32)[:, None]
    b_sum = B_nums_bin.sum(axis=1, dtype=np.int16).astype(np.float32)[None, :]
    union = a_sum + b_sum - inter

    a_has = (a_sum > 0).astype(np.float32)  # (N,1)
    b_has = (b_sum > 0).astype(np.float32)  # (1,M)

    neither = (a_has == 0) & (b_has == 0)
    xor = (a_has + b_has) == 1
    both = (a_has == 1) & (b_has == 1)

    out = np.empty_like(union, dtype=np.float32)
    out[neither] = 1.0
    out[xor] = 0.6
    out[both] = np.where(union[both] > 0, inter[both] / union[both], 1.0).astype(np.float32)
    return out


def token_count_penalty_matrix(featsA, featsB, gamma: float = 2.0) -> np.ndarray:
    """
    Penalize large differences in number of tokens. Returns (N,M) in [0,1].
    gamma controls harshness.
    """
    a_n = np.array([len(f.tokens) for f in featsA], dtype=np.float32)[:, None]
    b_n = np.array([len(f.tokens) for f in featsB], dtype=np.float32)[None, :]
    max_n = np.maximum(a_n, b_n)
    rel = np.where(max_n > 0, np.abs(a_n - b_n) / max_n, 0.0)
    return np.exp(-gamma * rel).astype(np.float32)


def lexical_score_matrix(A: list[str], B: list[str], workers: int = 0, no_count_penalty: bool = False) -> np.ndarray:
    """Compute a lexical similarity matrix between two string lists.

    Combines token-sort-ratio fuzziness, word-level Jaccard, and
    numeric compatibility with optional token-count penalty.

    Args:
        A: First list of strings (e.g. beta column names).
        B: Second list of strings (e.g. detection column names).
        workers: Number of parallel workers for rapidfuzz
            (-1 = all CPUs).
        no_count_penalty: If True, skip the token-count penalty.

    Returns:
        An (N, M) float32 similarity matrix where N = len(A) and
        M = len(B).
    """
    featsA = [generate_lexical_features(x) for x in A]
    featsB = [generate_lexical_features(x) for x in B]

    # tsr: compiled all-pairs
    A_norm = [f.norm for f in featsA]
    B_norm = [f.norm for f in featsB]
    tsr = process.cdist(A_norm, B_norm, scorer=fuzz.token_sort_ratio, score_cutoff=0, workers=workers)
    tsr = np.asarray(tsr, dtype=np.float32) / 100.0  # (N,M)

    # word_j: Jaccard on non-numeric tokens
    word_vocab = build_vocab(featsA, featsB, attr="words")
    A_words_bin = incidence_matrix(featsA, word_vocab, attr="words")
    B_words_bin = incidence_matrix(featsB, word_vocab, attr="words")
    word_j = jaccard_matrix(A_words_bin, B_words_bin)  # (N,M)

    # num_score: number_compatibility
    num_vocab = build_vocab(featsA, featsB, attr="nums")
    A_nums_bin = incidence_matrix(featsA, num_vocab, attr="nums")
    B_nums_bin = incidence_matrix(featsB, num_vocab, attr="nums")
    num_score = number_compatibility_matrix(A_nums_bin, B_nums_bin)  # (N,M)

    # Combine exactly as you specified:
    S = (0.45 * tsr + 0.10 * word_j + 0.45 * num_score).astype(np.float32)
    if no_count_penalty:
        return S
    # token-count penalty (uses feats you already built)
    tok_pen = token_count_penalty_matrix(featsA, featsB, gamma=1.0)

    # (optional) character-length penalty too; this is milder if you already do tok_pen
    # A_len = np.array([len(f.norm) for f in featsA], dtype=np.float32)[:, None]
    # B_len = np.array([len(f.norm) for f in featsB], dtype=np.float32)[None, :]
    # max_len = np.maximum(A_len, B_len)
    # rel_len = np.where(max_len > 0, np.abs(A_len - B_len) / max_len, 0.0)
    # len_pen = np.exp(-1.5 * rel_len).astype(np.float32)

    S = (S * tok_pen).astype(np.float32)
    return S


def _extract_best_subject_id_fields(user_input: Any, target_values: list[str]) -> tuple[str | None, str | None]:
    """Identify which metadata field best matches sample data indices.

    Collects candidate values from all metadata fields (including
    characteristics_ch1 sub-keys), then scores each against the sample
    data index using lexical_score_matrix to find the best-matching
    field and optional sub-key.

    Args:
        user_input: A GEO sample record whose attributes are scanned
            for candidate subject-ID values.
        target_values: Sorted list of sample identifiers from the
            methylation data index.

    Returns:
        A tuple of (field_name, key_name) where field_name is the best
        metadata attribute and key_name is the characteristics_ch1
        sub-key (or None).
    """
    field_name = None
    key_name = None
    candidate_dict = {}
    best_match = -1
    for attr, _value in vars(user_input).items():
        if attr in ["artifact", "relation", "platform_id"]:
            continue

        if attr not in candidate_dict:
            candidate_dict[attr] = {} if attr == "characteristics_ch1" else []

        if attr == "characteristics_ch1":
            for item in getattr(user_input, attr):
                for k, v in item.items():
                    if k not in candidate_dict[attr]:
                        candidate_dict[attr][k] = [v]
                    else:
                        candidate_dict[attr][k].append(v)
        else:
            for item in getattr(user_input, attr):
                attr_val = candidate_dict[attr]
                if isinstance(attr_val, list):
                    attr_val.extend(item)

    print(f"\nCandidate fields and values for subject extraction: {candidate_dict}")
    print(f"\nTarget values for subject extraction: {target_values}")
    for f, f_value in candidate_dict.items():
        if not f_value:
            continue
        if f == "characteristics_ch1" and isinstance(f_value, dict):
            for k, k_value in f_value.items():
                score_matrix = lexical_score_matrix(k_value, target_values)
                max_score = np.max(score_matrix)
                if max_score > best_match:
                    best_match = max_score
                    field_name = f
                    key_name = k
        elif isinstance(f_value, list):
            score_matrix = lexical_score_matrix(f_value, target_values)
            max_score = np.max(score_matrix)
            if max_score > best_match:
                best_match = max_score
                field_name = f
                key_name = None
    print(f"\nExtracting subject for field {field_name} and key {key_name})")

    return field_name, key_name


def _create_subject_id_mapping(
    accession_code: str, user_input: pd.DataFrame, metadata_dict: dict[str, Any], target_values: list[str]
) -> pd.DataFrame:
    """Build a mapping table linking GEO samples to best subject IDs.

    Inspects all metadata fields to find the one that lexically best
    matches the sample data index, then for each GEO sample extracts
    the corresponding subject identifier.  Also assigns the closest
    beta-format subject column value for downstream use.

    Args:
        accession_code: GEO accession identifier.
        user_input: A DataFrame of GEO sample-level records.
        metadata_dict: Full metadata dict keyed by GSM names, each
            containing field-value mappings.
        target_values: Sorted list of sample identifiers from the
            methylation data index.

    Returns:
        A DataFrame with columns "Sample", "Subject", and
        "Beta_Subjects".
    """

    def _get_subject_column_values(source_values: list[str], target_values: list[str]) -> Any:
        score_matrix = lexical_score_matrix(source_values, target_values)
        best_j = np.argmax(score_matrix, axis=1)
        ordered_target_values = [target_values[j] for j in best_j]
        print("Ordered target values has been assigned.")
        return ordered_target_values

    field_name, key_name = _extract_best_subject_id_fields(user_input, target_values)

    gsm_candidates: dict[str, list[str]] = {}
    all_candidates: set[str] = set()
    for gsm_name, gsm in metadata_dict["sample_metadata"].items():
        candidates: list[str] = []
        if field_name in gsm:
            if field_name == "characteristics_ch1":
                for item in gsm[field_name]:
                    k, k_value = item.split(":")
                    if k.strip() == key_name:
                        candidates.append(k_value)
            else:
                for item in gsm[field_name]:
                    candidates.append(item)
        candidates = list(sorted(set(candidates)))
        gsm_candidates[gsm_name] = candidates
        all_candidates.update(candidates)

    unique_candidates = sorted(all_candidates)
    score_matrix = lexical_score_matrix(unique_candidates, target_values, no_count_penalty=True)

    candidate_best: dict[str, tuple[float, str]] = {}
    best_j = np.argmax(score_matrix, axis=1)
    for i, j in enumerate(best_j):
        candidate_best[unique_candidates[i]] = (score_matrix[i, j], target_values[j])

    rows = []
    for gsm_name, candidates in gsm_candidates.items():
        subject = None
        if candidates:
            subject = max(candidates, key=lambda c: candidate_best[c][0])
            score, sample = candidate_best[subject]
            print(f"\nExtracted subject {subject} for value {sample} in field {field_name} and key {key_name} with score {score}")
        rows.append({"Sample": gsm_name, "Subject": subject})

    df = pd.DataFrame(rows)
    print("\nConstructed subject mapping DataFrame:\n")
    df["Beta_Subjects"] = _get_subject_column_values(df["Subject"].tolist(), target_values)
    print("Beta_Subjects column added to mapping DataFrame:\n")
    return df
