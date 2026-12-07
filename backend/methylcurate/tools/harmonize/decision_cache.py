__all__ = [
    "compute_labels_sha256",
    "load_harmonization_decision_cache",
    "save_harmonization_decision_cache",
]

import hashlib
import json
import os
import re

from pydantic import ValidationError

from ...contracts.harmonize import HarmonizationDecisionCacheEntry

DECISION_CACHE_DIR_NAME = "harmonization_decision_cache"


def _default_cache_root() -> str:
    """Return the shared decision cache root, preferring the configured cache directory.

    Uses ``AAIS_CACHE_DIR`` when set (the shared persistent cache folder), so
    decision cache entries live with the other shared caches rather than in the
    per-run outputs. Falls back to ``AAIS_OUTPUT_DIR`` when the cache directory
    is not configured.

    Returns:
        The default decision cache root path.
    """
    cache_dir = os.getenv("AAIS_CACHE_DIR")
    if cache_dir:
        return os.path.join(cache_dir, DECISION_CACHE_DIR_NAME)
    return os.path.join(os.getenv("AAIS_OUTPUT_DIR", "outputs"), DECISION_CACHE_DIR_NAME)


def _sanitize_cache_component(component: str) -> str:
    """Make a string safe to use as a cache path component.

    Args:
        component: The raw component (model name, provider, accession, ...).

    Returns:
        The component with any character outside [A-Za-z0-9._-] replaced by underscores.
    """
    return re.sub(r"[^A-Za-z0-9._-]+", "_", component)


def _model_cache_dir(cache_root: str, provider: str, model: str) -> str:
    """Return the model-scoped cache directory for a provider/model pair.

    Args:
        cache_root: The shared decision cache root.
        provider: The LLM provider name.
        model: The LLM model name.

    Returns:
        The path of the directory holding this model's cache entries.
    """
    return os.path.join(cache_root, f"{_sanitize_cache_component(provider)}__{_sanitize_cache_component(model)}")


def _cache_file_path(cache_root: str, provider: str, model: str, accession_code: str, concept: str, labels_sha256: str) -> str:
    """Return the cache file path for one dataset/concept/model combination.

    Args:
        cache_root: The shared decision cache root.
        provider: The LLM provider name.
        model: The LLM model name.
        accession_code: The GEO accession code.
        concept: The harmonized concept (e.g. "disease").
        labels_sha256: The sha256 of the accession, concept, field name, and sorted raw labels.

    Returns:
        The path of the JSON cache file.
    """
    model_dir = _model_cache_dir(cache_root, provider, model)
    filename = f"{_sanitize_cache_component(accession_code)}__{_sanitize_cache_component(concept)}__{labels_sha256[:16]}.json"
    return os.path.join(model_dir, filename)


def compute_labels_sha256(accession_code: str, concept: str, field_name: str, source_labels: list[str]) -> str:
    """Compute a deterministic key hash over the identity of the data being harmonized.

    Args:
        accession_code: The GEO accession code.
        concept: The harmonized concept (e.g. "disease").
        field_name: The native metadata field the raw values were extracted from.
        source_labels: The raw labels found in the column.

    Returns:
        A sha256 hex digest of the accession, concept, field name, and sorted raw labels.
    """
    m = hashlib.sha256()
    for part in (accession_code, concept, field_name, *sorted(source_labels)):
        m.update(part.encode("utf-8"))
        m.update(b"\x1f")
    return m.hexdigest()


def save_harmonization_decision_cache(cache_root: str | None, entry: HarmonizationDecisionCacheEntry) -> str:
    """Write a decision cache entry to the model-scoped cache directory.

    The entry is written to a temporary file and moved into place atomically so
    concurrent runs sharing the cache directory cannot interleave partial writes.

    Args:
        cache_root: The shared decision cache root, or None to use the default
            (``{AAIS_OUTPUT_DIR}/harmonization_decision_cache``).
        entry: The cache entry to persist.

    Returns:
        The path of the written cache file.
    """
    resolved_root = cache_root or _default_cache_root()
    path = _cache_file_path(resolved_root, entry.provider, entry.model, entry.accession_code, entry.concept, entry.labels_sha256)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(entry.model_dump(), f, indent=2)
    os.replace(tmp_path, path)
    return path


def load_harmonization_decision_cache(
    cache_root: str | None,
    *,
    model: str,
    provider: str,
    accession_code: str,
    concept: str,
    field_name: str,
    source_labels: list[str],
) -> HarmonizationDecisionCacheEntry | None:
    """Load a cached decision entry matching the current model and data.

    Reuse is model-scoped: an entry is honored only when it was written for the
    same model/provider and the identity hash of the data being harmonized is
    unchanged. Returns None on any mismatch or parse failure.

    Args:
        cache_root: The shared decision cache root, or None to use the default.
        model: The current LLM model name.
        provider: The current LLM provider name.
        accession_code: The GEO accession code.
        concept: The harmonized concept (e.g. "disease").
        field_name: The native metadata field the raw values were extracted from.
        source_labels: The raw labels found in the column.

    Returns:
        The matching cache entry, or None when no valid matching entry exists.
    """
    resolved_root = cache_root or _default_cache_root()
    labels_sha256 = compute_labels_sha256(accession_code, concept, field_name, source_labels)
    path = _cache_file_path(resolved_root, provider, model, accession_code, concept, labels_sha256)
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            payload = json.load(f)
        entry = HarmonizationDecisionCacheEntry.model_validate(payload)
    except (OSError, json.JSONDecodeError, ValidationError):
        return None
    if entry.labels_sha256 != labels_sha256:
        return None
    return entry
