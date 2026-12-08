class TestPopulateMainDatasets:
    @staticmethod
    def _make_runner():
        from methylcurate.agent.runtime.chat_runner import StreamingRunner

        return object.__new__(StreamingRunner)

    @staticmethod
    def _artifact(tmp_path, kind, accession_code=None, name="artifact.bin"):
        from methylcurate.contracts.common import ArtifactRef

        path = tmp_path / name
        path.write_bytes(b"data")
        return ArtifactRef(path=str(path), kind=kind, accession_code=accession_code)

    def test_mixed_artifacts_with_none_accession_codes(self, tmp_path):
        runner = self._make_runner()
        artifacts = [
            self._artifact(tmp_path, "metadata_cache", None, "cache.parquet"),
            self._artifact(tmp_path, "preqc_methylation_data", "GSE67890", "preqc2.csv"),
            self._artifact(tmp_path, "preqc_methylation_data", "GSE12345", "preqc.csv"),
            self._artifact(tmp_path, "postqc_methylation_data", "GSE12345", "postqc.csv"),
            self._artifact(tmp_path, "benchmark_summary", "GSE67890", "bench.json"),
        ]

        statuses = runner._populate_main_datasets(artifacts)

        assert sorted(statuses) == ["GSE12345", "GSE67890"]
        assert statuses["GSE12345"]["geo_retrieval"].status == "completed"
        assert statuses["GSE12345"]["quality_control"].status == "completed"
        assert statuses["GSE67890"]["geo_retrieval"].status == "completed"
        assert statuses["GSE67890"]["benchmarking"].status == "completed"
        assert "quality_control" not in statuses["GSE67890"]

    def test_artifacts_with_none_accession_code_do_not_crash(self, tmp_path):
        runner = self._make_runner()
        artifacts = [
            self._artifact(tmp_path, "metadata_cache", None, "cache.parquet"),
            self._artifact(tmp_path, "metadata_extraction_protocol", None, "protocol.json"),
        ]

        statuses = runner._populate_main_datasets(artifacts)

        assert statuses == {}

    def test_typed_artifacts_with_none_accession_code_are_skipped(self, tmp_path):
        runner = self._make_runner()
        artifacts = [
            self._artifact(tmp_path, "preqc_methylation_data", None, "preqc.csv"),
            self._artifact(tmp_path, "postqc_methylation_data", None, "postqc.csv"),
            self._artifact(tmp_path, "benchmark_summary", None, "bench.json"),
        ]

        statuses = runner._populate_main_datasets(artifacts)

        assert statuses == {}

    def test_empty_artifacts(self):
        runner = self._make_runner()

        assert runner._populate_main_datasets([]) == {}
