import os

from methylcurate.tools.clocks.clock_cache import (
    CLOCK_CACHE_DIR_NAME,
    resolve_clock_cache_dir,
)


class TestResolveClockCacheDir:
    def test_uses_shared_cache_dir_when_configured(self, tmp_path, monkeypatch):
        cache_dir = os.path.join(str(tmp_path), "shared-cache")
        monkeypatch.setenv("AAIS_CACHE_DIR", cache_dir)

        result = resolve_clock_cache_dir(os.path.join(str(tmp_path), "outputs", "analysis", "clocks"))

        assert result == os.path.join(cache_dir, CLOCK_CACHE_DIR_NAME)
        assert os.path.isdir(result)

    def test_creates_shared_clocks_dir_if_missing(self, tmp_path, monkeypatch):
        cache_dir = os.path.join(str(tmp_path), "shared-cache")
        monkeypatch.setenv("AAIS_CACHE_DIR", cache_dir)

        result = resolve_clock_cache_dir("fallback")

        assert os.path.isdir(result)
        assert not os.path.exists(os.path.join(str(tmp_path), "fallback"))

    def test_returns_fallback_when_cache_dir_unset(self, tmp_path, monkeypatch):
        monkeypatch.delenv("AAIS_CACHE_DIR", raising=False)
        fallback_dir = os.path.join(str(tmp_path), "outputs", "analysis", "clocks")

        result = resolve_clock_cache_dir(fallback_dir)

        assert result == fallback_dir

    def test_expands_user_in_cache_dir(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AAIS_CACHE_DIR", "~/cache")

        result = resolve_clock_cache_dir("fallback")

        assert result.startswith(os.path.expanduser("~"))
        assert result == os.path.join(os.path.expanduser("~/cache"), CLOCK_CACHE_DIR_NAME)
