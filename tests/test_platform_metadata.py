import gzip
import os
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import HumanMessage


def _write_soft_file(path, gpls, titles=None):
    """Write a minimal GEO family SOFT file with the given platforms."""
    os.makedirs(os.path.dirname(os.path.abspath(str(path))), exist_ok=True)
    lines = ["!Series_title = Test Series"]
    lines.extend(f"!Series_platform_id = {gpl}" for gpl in gpls)
    lines.append("!Series_summary = A test series")
    for gpl in gpls:
        title = (titles or {}).get(gpl)
        if title is not None:
            lines.append(f"^PLATFORM = {gpl}")
            lines.append(f"!Platform_title = {title}")
    content = "\n".join(lines) + "\n"
    if str(path).endswith(".gz"):
        with gzip.open(path, "wt") as f:
            f.write(content)
    else:
        with open(path, "w") as f:
            f.write(content)
    return str(path)


def _fake_response(text):
    """Build a mocked requests response with the given body (HTTP 200)."""
    response = MagicMock()
    response.text = text
    response.raise_for_status.return_value = None
    return response


class TestParsePlatformMetadataFromSoftFile:
    def test_parses_gzipped_soft_file(self, tmp_path):
        from methylcurate.tools.geo.extract_sample_level_metadata import _parse_platform_metadata_from_soft_file

        path = _write_soft_file(
            tmp_path / "GSE1_family.soft.gz",
            ["GPL13534"],
            titles={"GPL13534": "Illumina HumanMethylation450 BeadChip"},
        )
        gpls, titles = _parse_platform_metadata_from_soft_file(path)
        assert gpls == ["GPL13534"]
        assert titles == {"GPL13534": "Illumina HumanMethylation450 BeadChip"}

    def test_parses_plain_soft_file_preserving_order(self, tmp_path):
        from methylcurate.tools.geo.extract_sample_level_metadata import _parse_platform_metadata_from_soft_file

        path = _write_soft_file(tmp_path / "GSE1_family.soft", ["GPL23976", "GPL13534"], titles={"GPL13534": "450K"})
        gpls, titles = _parse_platform_metadata_from_soft_file(path)
        assert gpls == ["GPL23976", "GPL13534"]
        assert titles == {"GPL13534": "450K"}

    def test_deduplicates_and_ignores_malformed_lines(self, tmp_path):
        from methylcurate.tools.geo.extract_sample_level_metadata import _parse_platform_metadata_from_soft_file

        content = "\n".join(
            [
                "!Series_platform_id = GPL13534",
                "!Series_platform_id = GPL13534",
                "!Series_platform_id",
                "!Series_platform_id =   ",
                "^PLATFORM",
                "!Platform_title = Orphan Title",
                "^PLATFORM = GPL13534",
                "!Platform_title = Illumina HumanMethylation450",
            ]
        )
        path = tmp_path / "GSE1_family.soft"
        path.write_text(content)
        gpls, titles = _parse_platform_metadata_from_soft_file(str(path))
        assert gpls == ["GPL13534"]
        assert titles == {"GPL13534": "Illumina HumanMethylation450"}


class TestGetPlatformGpls:
    def test_prefers_local_soft_file_without_http(self, tmp_path, monkeypatch):
        from methylcurate.tools.geo.extract_sample_level_metadata import get_platform_gpls

        mock_get = MagicMock(return_value=_fake_response(""))
        monkeypatch.setattr("methylcurate.tools.geo.extract_sample_level_metadata.requests.get", mock_get)
        path = _write_soft_file(tmp_path / "GSE12345_family.soft.gz", ["GPL13534"])
        assert get_platform_gpls(accession_code="GSE12345", soft_file_path=path) == ["GPL13534"]
        mock_get.assert_not_called()

    def test_uses_gse_metadata_without_http(self, monkeypatch):
        from methylcurate.tools.geo.extract_sample_level_metadata import get_platform_gpls

        mock_get = MagicMock(return_value=_fake_response(""))
        monkeypatch.setattr("methylcurate.tools.geo.extract_sample_level_metadata.requests.get", mock_get)
        gse = MagicMock()
        gse.metadata = {"platform_id": ["GPL8490"]}
        assert get_platform_gpls(gse=gse, accession_code="GSE12345") == ["GPL8490"]
        mock_get.assert_not_called()

    def test_falls_back_to_http_when_no_local_sources(self, monkeypatch):
        from methylcurate.tools.geo.extract_sample_level_metadata import get_platform_gpls

        mock_get = MagicMock(return_value=_fake_response("!Series_platform_id = GPL21145\n"))
        monkeypatch.setattr("methylcurate.tools.geo.extract_sample_level_metadata.requests.get", mock_get)
        assert get_platform_gpls(accession_code="GSE12345") == ["GPL21145"]

    def test_falls_back_to_http_when_soft_file_missing(self, tmp_path, monkeypatch):
        from methylcurate.tools.geo.extract_sample_level_metadata import get_platform_gpls

        mock_get = MagicMock(return_value=_fake_response("!Series_platform_id = GPL21145\n"))
        monkeypatch.setattr("methylcurate.tools.geo.extract_sample_level_metadata.requests.get", mock_get)
        missing_path = str(tmp_path / "nonexistent_family.soft.gz")
        assert get_platform_gpls(accession_code="GSE12345", soft_file_path=missing_path) == ["GPL21145"]

    def test_raises_when_all_sources_fail(self, monkeypatch):
        from methylcurate.tools.geo.extract_sample_level_metadata import get_platform_gpls

        html_response = _fake_response("<html><body>Blocked</body></html>")
        monkeypatch.setattr("methylcurate.tools.geo.extract_sample_level_metadata.requests.get", MagicMock(return_value=html_response))
        with pytest.raises(RuntimeError, match="Could not determine platform GPLs"):
            get_platform_gpls(accession_code="GSE12345")


class TestGetPlatformMetadata:
    def test_resolves_fully_offline_from_soft_file(self, tmp_path, monkeypatch):
        from methylcurate.tools.geo.extract_sample_level_metadata import get_platform_metadata

        mock_get = MagicMock(return_value=_fake_response(""))
        monkeypatch.setattr("methylcurate.tools.geo.extract_sample_level_metadata.requests.get", mock_get)
        path = _write_soft_file(
            tmp_path / "GSE12345_family.soft.gz",
            ["GPL13534"],
            titles={"GPL13534": "Illumina HumanMethylation450 BeadChip"},
        )
        result = get_platform_metadata(accession_code="GSE12345", soft_file_path=path)
        assert result == {"platform_id": "GPL13534", "title": "Illumina HumanMethylation450 BeadChip"}
        mock_get.assert_not_called()

    def test_title_falls_back_to_http_when_not_in_soft_file(self, tmp_path, monkeypatch):
        from methylcurate.tools.geo.extract_sample_level_metadata import get_platform_metadata

        mock_get = MagicMock(return_value=_fake_response("!Platform_title = Illumina MethylationEPIC\n"))
        monkeypatch.setattr("methylcurate.tools.geo.extract_sample_level_metadata.requests.get", mock_get)
        path = _write_soft_file(tmp_path / "GSE12345_family.soft.gz", ["GPL23976"])
        result = get_platform_metadata(accession_code="GSE12345", soft_file_path=path)
        assert result == {"platform_id": "GPL23976", "title": "Illumina MethylationEPIC"}

    def test_title_falls_back_to_gpl_id_when_http_fails(self, tmp_path, monkeypatch):
        from methylcurate.tools.geo.extract_sample_level_metadata import get_platform_metadata

        mock_get = MagicMock(return_value=_fake_response("<html>Blocked</html>"))
        monkeypatch.setattr("methylcurate.tools.geo.extract_sample_level_metadata.requests.get", mock_get)
        path = _write_soft_file(tmp_path / "GSE12345_family.soft.gz", ["GPL23976"])
        result = get_platform_metadata(accession_code="GSE12345", soft_file_path=path)
        assert result == {"platform_id": "GPL23976", "title": "GPL23976"}


def _make_geo_state(tmp_path, accession="GSE12345"):
    from methylcurate.agent.state.models import GeoDatasetState, GEOIngestionConfig, GeoIngestionSubgraphState

    output_root = tmp_path / "outputs"
    output_root.mkdir(exist_ok=True)
    config = GEOIngestionConfig(output_root=str(output_root), accessions=[accession])
    datasets = {accession: GeoDatasetState(accession=accession, output_dir=os.path.join(str(output_root), accession))}
    return GeoIngestionSubgraphState(
        run_id="test-run",
        config=config,
        datasets=datasets,
        messages=[
            HumanMessage(
                content="test request",
                id="msg-1",
                additional_kwargs={"created_at": "2024-01-01T00:00:00"},
            )
        ],
    )


class TestGeoDownloadNodePlatformMetadata:
    def _mock_download_results(self, tmp_path, accession, soft_path):
        from methylcurate.contracts.common import ArtifactRef
        from methylcurate.contracts.geo import GEODownloadBatchResult, GEODownloadResult

        soft_artifact = ArtifactRef(path=str(soft_path), kind="soft_file", accession_code=accession)
        download_result = GEODownloadResult(accession=accession, artifact=soft_artifact, status="success", error=None)
        batch_result = GEODownloadBatchResult(results=[download_result], batch_status="success")

        def fake_download_geo_datasets(config, batch):
            return [soft_artifact], [{accession: []}], batch_result

        return fake_download_geo_datasets

    def test_passes_soft_file_path_to_platform_lookup(self, tmp_path, monkeypatch):
        from methylcurate.agent.nodes.geo import download as download_node_module

        accession = "GSE12345"
        soft_path = _write_soft_file(
            tmp_path / "outputs" / accession / f"{accession}_family.soft.gz",
            ["GPL13534"],
            titles={"GPL13534": "Illumina HumanMethylation450"},
        )
        monkeypatch.setattr(download_node_module, "download_geo_datasets", self._mock_download_results(tmp_path, accession, soft_path))

        platform_calls = []

        def spy_get_platform_metadata(**kwargs):
            platform_calls.append(kwargs)
            return {"platform_id": "GPL13534", "title": "Illumina HumanMethylation450"}

        monkeypatch.setattr(download_node_module, "get_platform_metadata", spy_get_platform_metadata)

        state = _make_geo_state(tmp_path, accession)
        result = download_node_module.geo_download_node(state, {"configurable": {"thread_id": "test-thread"}})

        assert platform_calls[0]["accession_code"] == accession
        assert platform_calls[0]["soft_file_path"] == str(soft_path)
        dataset_state = result.update["datasets"][accession]  # ty: ignore[not-subscriptable]
        assert dataset_state.platform_metadata is not None
        assert dataset_state.platform_metadata.platform_id == "GPL13534"

    def test_platform_lookup_failure_records_warning_instead_of_crashing(self, tmp_path, monkeypatch):
        from methylcurate.agent.nodes.geo import download as download_node_module

        accession = "GSE12345"
        soft_path = _write_soft_file(tmp_path / "outputs" / accession / f"{accession}_family.soft.gz", ["GPL13534"])
        monkeypatch.setattr(download_node_module, "download_geo_datasets", self._mock_download_results(tmp_path, accession, soft_path))

        def failing_get_platform_metadata(**kwargs):
            raise RuntimeError(f"Could not determine platform GPLs for {kwargs.get('accession_code')}")

        monkeypatch.setattr(download_node_module, "get_platform_metadata", failing_get_platform_metadata)

        state = _make_geo_state(tmp_path, accession)
        result = download_node_module.geo_download_node(state, {"configurable": {"thread_id": "test-thread"}})

        dataset_state = result.update["datasets"][accession]  # ty: ignore[not-subscriptable]
        assert dataset_state.platform_metadata is None
        assert any("Could not determine platform metadata" in w for w in dataset_state.warnings)
        assert dataset_state.steps["download_soft"].status == "completed"
