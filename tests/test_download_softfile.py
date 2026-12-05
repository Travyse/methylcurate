import inspect
import os
import tempfile
from unittest.mock import patch


class TestDownloadReturnType:
    def test_return_type_is_artifactref_not_path(self):
        from methylcurate.tools.geo.download_softfile import download

        sig = inspect.signature(download)
        annotation_str = str(sig.return_annotation)
        assert "ArtifactRef" in annotation_str
        assert "Path" not in annotation_str


class TestParallelDownloadsReturnType:
    def test_return_type_is_dict_of_list_artifactref(self):
        from methylcurate.tools.geo.download_softfile import parallel_downloads

        sig = inspect.signature(parallel_downloads)
        annotation = str(sig.return_annotation)
        assert "ArtifactRef" in annotation
        assert "dict" in annotation
        assert "list" in annotation
        assert "Path" not in annotation


class TestDownloadGeoDatasetErrorHandling:
    @patch("methylcurate.tools.geo.download_softfile.os.makedirs")
    @patch("methylcurate.tools.geo.download_softfile.os.path.exists")
    @patch("methylcurate.tools.geo.download_softfile.download_family_soft")
    def test_error_msg_initialized_when_all_retries_fail(self, mock_download, mock_exists, mock_makedirs):
        from methylcurate.tools.geo.download_softfile import _download_geo_dataset

        mock_exists.side_effect = lambda p: not p.endswith("_family.soft.gz")
        mock_download.side_effect = ConnectionError("network down")

        with tempfile.TemporaryDirectory() as tmpdir:
            artifacts, supp, result = _download_geo_dataset("GSE12345", tmpdir)
            assert result.status == "failed"
            assert result.error is not None
            assert isinstance(result.error, str)


class TestDeadCodeRemoved:
    def test_download_function_has_no_duplicate_cache_check(self):
        from methylcurate.tools.geo.download_softfile import download

        source = inspect.getsource(download)
        lines = [line for line in source.split("\n") if "if os.path.exists(cache_download_path)" in line]
        assert len(lines) <= 1, f"Found {len(lines)} duplicate cache checks"


class TestResolveCacheDir:
    def test_env_unset_uses_derived_default(self, tmp_path, monkeypatch):
        from methylcurate.tools.geo.download_softfile import _resolve_cache_dir

        monkeypatch.delenv("AAIS_CACHE_DIR", raising=False)
        base_dir = os.path.join(str(tmp_path), "run_id", "data", "GSE12345")

        resolved = _resolve_cache_dir(base_dir)

        assert resolved == os.path.join(str(tmp_path), "cache")
        assert os.path.isdir(resolved)

    def test_env_set_creates_missing_custom_dir(self, tmp_path, monkeypatch):
        from methylcurate.tools.geo.download_softfile import _resolve_cache_dir

        custom = tmp_path / "nested" / "geo_cache"
        monkeypatch.setenv("AAIS_CACHE_DIR", str(custom))

        resolved = _resolve_cache_dir(os.path.join(str(tmp_path), "run_id", "data", "GSE12345"))

        assert resolved == str(custom)
        assert custom.is_dir()

    def test_env_set_expands_user_home(self, tmp_path, monkeypatch):
        from methylcurate.tools.geo.download_softfile import _resolve_cache_dir

        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("AAIS_CACHE_DIR", "~/geo_cache")

        resolved = _resolve_cache_dir("irrelevant")

        assert resolved == str(tmp_path / "geo_cache")
        assert (tmp_path / "geo_cache").is_dir()


class TestDownloadWithCustomCacheDir:
    def _fake_response(self, chunks=(b"data",), content_length="4"):
        class FakeResponse:
            headers = {"Content-Length": content_length}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def raise_for_status(self):
                pass

            def iter_content(self, chunk_size):
                return iter(chunks)

        return FakeResponse()

    def test_cache_hit_in_custom_dir_skips_download(self, tmp_path, monkeypatch):
        from methylcurate.tools.geo import download_softfile

        custom = tmp_path / "geo_cache"
        custom.mkdir()
        (custom / "GSE12345_processed.csv").write_bytes(b"cached")
        monkeypatch.setenv("AAIS_CACHE_DIR", str(custom))

        def fail_get(*args, **kwargs):
            raise AssertionError("download should not be attempted")

        monkeypatch.setattr(download_softfile.requests, "get", fail_get)

        url = "https://ftp.example.com/files/GSE12345_processed.csv"
        artifact = download_softfile.download("GSE12345", url, destdir=str(tmp_path / "out"))

        assert artifact.path == os.path.join(str(custom), "GSE12345_processed.csv")
        assert artifact.kind == "supplementary_file_methylation_data"
        assert artifact.bytes == len(b"cached")

    def test_cache_miss_creates_and_writes_to_custom_dir(self, tmp_path, monkeypatch):
        from methylcurate.tools.geo import download_softfile

        custom = tmp_path / "nested" / "geo_cache"
        monkeypatch.setenv("AAIS_CACHE_DIR", str(custom))

        def fake_get(*args, **kwargs):
            return self._fake_response()

        monkeypatch.setattr(download_softfile.requests, "get", fake_get)

        url = "https://ftp.example.com/files/GSE12345_processed.csv"
        artifact = download_softfile.download("GSE12345", url, destdir=str(tmp_path / "out"))

        assert artifact.path == os.path.join(str(custom), "GSE12345_processed.csv")
        assert (custom / "GSE12345_processed.csv").read_bytes() == b"data"
        assert custom.is_dir()
