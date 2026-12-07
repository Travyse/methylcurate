__all__ = ["CLOCK_CACHE_DIR_NAME", "resolve_clock_cache_dir"]

import os

CLOCK_CACHE_DIR_NAME = "clocks"


def resolve_clock_cache_dir(fallback_dir: str) -> str:
    """Return the clock model cache directory, preferring the shared persistent cache.

    Uses ``AAIS_CACHE_DIR`` when set (the shared persistent cache folder), so the
    clock weight files pyaging downloads are reused across runs instead of being
    redownloaded into each run's output directory. Falls back to the provided
    per-run directory otherwise, preserving the historical behavior.

    Args:
        fallback_dir: Per-run directory to use when the shared cache is not
            configured (e.g. ``{output_root}/clocks``).

    Returns:
        The directory pyaging should deposit clock files into, created if needed.
    """
    cache_dir = os.getenv("AAIS_CACHE_DIR")
    if cache_dir:
        clock_cache_dir = os.path.join(os.path.expanduser(cache_dir), CLOCK_CACHE_DIR_NAME)
        os.makedirs(clock_cache_dir, exist_ok=True)
        return clock_cache_dir
    return fallback_dir
