import inspect
import os

import pandas as pd
import pytest
from methylcurate.contracts.common import ArtifactRef
from methylcurate.utils.helper import compute_sha256
from scipy import stats


def _write_mapping_artifact(tmp_path, rows, accession_code="GSE1"):
    path = os.path.join(str(tmp_path), "disease_harmonization_metadata.csv")
    pd.DataFrame(rows).to_csv(path, index=True)
    return ArtifactRef.model_validate(
        {
            "accession_code": accession_code,
            "path": path,
            "kind": "disease_harmonization_mapping",
            "sha256": compute_sha256(path, is_path=True),
            "bytes": os.path.getsize(path),
            "created_at": "2026-12-07T00:00:00+00:00",
        }
    )


class TestRaiseNotReturn:
    def test_get_available_methylation_dataframe_raises(self):
        """Verify the function raises ValueError, not returns it."""
        from methylcurate.tools.clocks.inference import get_available_methylation_dataframe

        with pytest.raises(ValueError, match="No methylation data"):
            get_available_methylation_dataframe("GSE1", artifacts=[])

    def test_get_dataset_predictions_raises(self):
        """Verify the function raises ValueError, not returns it."""
        from methylcurate.tools.clocks.inference import get_dataset_predictions

        with pytest.raises(ValueError, match="No dataset predictions"):
            get_dataset_predictions("GSE1", artifacts=[])


class TestMutableDefaultArguments:
    def test_compute_mae_default_is_none_not_empty_list(self):
        from methylcurate.tools.clocks.inference import compute_mae

        sig = inspect.signature(compute_mae)
        default = sig.parameters["clocks"].default
        assert default is None

    def test_compute_medae_default_is_none_not_empty_list(self):
        from methylcurate.tools.clocks.inference import compute_medae

        sig = inspect.signature(compute_medae)
        default = sig.parameters["clocks"].default
        assert default is None

    def test_compute_pearson_r_default_is_none_not_empty_list(self):
        from methylcurate.tools.clocks.inference import compute_pearson_r

        sig = inspect.signature(compute_pearson_r)
        default = sig.parameters["clocks"].default
        assert default is None

    def test_mutable_default_does_not_persist_state(self):
        """Verify that when clocks=None, two sequential calls don't share state."""
        from methylcurate.tools.clocks.inference import compute_mae

        df = pd.DataFrame(
            {
                "Accession_Code": ["GSE1", "GSE1"],
                "Disease_Status": ["Control", "Case"],
                "age": [50, 60],
                "horvath_accel": [1.0, -0.5],
                "horvath": [51.0, 59.5],
            }
        )
        extraction_protocol = {"disease_status": {"extraction": {"control_value": "Control"}}}
        result1 = compute_mae(df, extraction_protocol)
        result2 = compute_mae(df, extraction_protocol)
        assert len(result1) == len(result2)


class TestGetHarmonizedControlLabel:
    protocol = {"disease_status": {"extraction": {"control_value": "control"}}}

    def _mapping_rows(self):
        return [
            {"original_label": "control", "harmonized_label": "Control"},
            {"original_label": "AD", "harmonized_label": "Alzheimer disease"},
        ]

    def test_maps_raw_control_value_to_harmonized_label(self, tmp_path):
        from methylcurate.tools.clocks.inference import get_harmonized_control_label

        artifact = _write_mapping_artifact(tmp_path, self._mapping_rows())
        assert get_harmonized_control_label("GSE1", [artifact], self.protocol) == "Control"

    def test_falls_back_to_raw_value_without_mapping_artifact(self):
        from methylcurate.tools.clocks.inference import get_harmonized_control_label

        assert get_harmonized_control_label("GSE1", [], self.protocol) == "control"

    def test_falls_back_to_raw_value_when_label_not_in_mapping(self, tmp_path):
        from methylcurate.tools.clocks.inference import get_harmonized_control_label

        artifact = _write_mapping_artifact(tmp_path, self._mapping_rows())
        protocol = {"disease_status": {"extraction": {"control_value": "CTRL"}}}
        assert get_harmonized_control_label("GSE1", [artifact], protocol) == "CTRL"

    def test_returns_none_without_control_value(self, tmp_path):
        from methylcurate.tools.clocks.inference import get_harmonized_control_label

        artifact = _write_mapping_artifact(tmp_path, self._mapping_rows())
        protocol = {"disease_status": {"extraction": {"control_value": None}}}
        assert get_harmonized_control_label("GSE1", [artifact], protocol) is None

    def test_matches_numeric_control_coding_across_dtypes(self, tmp_path):
        from methylcurate.tools.clocks.inference import get_harmonized_control_label

        rows = [
            {"original_label": 2, "harmonized_label": "schizophrenia"},
            {"original_label": 1, "harmonized_label": "Control"},
        ]
        artifact = _write_mapping_artifact(tmp_path, rows)
        protocol = {"disease_status": {"extraction": {"control_value": "1"}}}
        assert get_harmonized_control_label("GSE1", [artifact], protocol) == "Control"


class TestClockMetrics:
    extraction_protocol = {"disease_status": {"extraction": {"control_value": "Control"}}}

    def _make_prediction_df(self):
        return pd.DataFrame(
            {
                "Accession_Code": ["GSE1"] * 4,
                "Disease_Status": ["Control", "Control", "Control", "Case"],
                "age": [50.0, 60.0, 70.0, 80.0],
                "horvath2013": [55.0, 58.0, 68.0, 10.0],
                "horvath2013_accel": [0.5, -1.0, 2.0, 9.0],
                "dunedinpace": [1.02, 0.98, 1.05, 1.30],
                "dunedinpace_accel": [1.02, 0.98, 1.05, 1.30],
            }
        )

    def test_mae_uses_prediction_column(self):
        from methylcurate.tools.clocks.inference import compute_mae

        result = compute_mae(self._make_prediction_df(), self.extraction_protocol, clocks=["horvath2013"])
        row = result[result["Clock"] == "horvath2013"]
        assert len(row) == 1
        assert row["MAE_score"].iloc[0] == pytest.approx(3.0)

    def test_medae_uses_prediction_column(self):
        from methylcurate.tools.clocks.inference import compute_medae

        result = compute_medae(self._make_prediction_df(), self.extraction_protocol, clocks=["horvath2013"])
        row = result[result["Clock"] == "horvath2013"]
        assert len(row) == 1
        assert row["MedAE_score"].iloc[0] == pytest.approx(2.0)

    def test_pearson_r_uses_prediction_column(self):
        from methylcurate.tools.clocks.inference import compute_pearson_r

        result = compute_pearson_r(self._make_prediction_df(), self.extraction_protocol, clocks=["horvath2013"])
        row = result[result["Clock"] == "horvath2013"]
        expected = stats.pearsonr([55.0, 58.0, 68.0], [50.0, 60.0, 70.0])[0]
        assert len(row) == 1
        assert row["Pearson_R_score"].iloc[0] == pytest.approx(expected)

    def test_non_control_samples_excluded(self):
        from methylcurate.tools.clocks.inference import compute_mae

        result = compute_mae(self._make_prediction_df(), self.extraction_protocol, clocks=["horvath2013"])
        assert result["MAE_score"].iloc[0] == pytest.approx(3.0)

    def test_pace_clocks_excluded_from_metrics(self):
        from methylcurate.tools.clocks.inference import compute_mae, compute_medae, compute_pearson_r

        df = self._make_prediction_df()
        for compute_fn in (compute_mae, compute_medae, compute_pearson_r):
            result = compute_fn(df, self.extraction_protocol, clocks=["horvath2013", "dunedinpace"])
            clocks = result["Clock"].tolist()
            assert "horvath2013" in clocks
            assert "dunedinpace" not in clocks

    def test_missing_clock_column_skipped(self):
        from methylcurate.tools.clocks.inference import compute_mae

        result = compute_mae(self._make_prediction_df(), self.extraction_protocol, clocks=["hannum", "horvath2013"])
        assert result["Clock"].tolist() == ["horvath2013"]

    def test_control_label_override_filters_on_harmonized_label(self):
        from methylcurate.tools.clocks.inference import compute_mae

        protocol = {"disease_status": {"extraction": {"control_value": "control"}}}
        df = self._make_prediction_df()
        result = compute_mae(df, protocol, clocks=["horvath2013"])
        assert result.empty

        result = compute_mae(df, protocol, clocks=["horvath2013"], control_label="Control")
        row = result[result["Clock"] == "horvath2013"]
        assert len(row) == 1
        assert row["MAE_score"].iloc[0] == pytest.approx(3.0)

    def test_empty_metric_frames_keep_merge_columns(self):
        from methylcurate.tools.clocks.inference import compute_mae, compute_medae, compute_pearson_r

        df = self._make_prediction_df()
        mae = compute_mae(df, self.extraction_protocol, clocks=["dunedinpace"])
        medae = compute_medae(df, self.extraction_protocol, clocks=["dunedinpace"])
        pearson = compute_pearson_r(df, self.extraction_protocol, clocks=["dunedinpace"])
        for result, score in ((mae, "MAE_score"), (medae, "MedAE_score"), (pearson, "Pearson_R_score")):
            assert result.empty
            assert result.columns.tolist() == ["Accession_Code", "Clock", score]
        merged = mae.merge(medae, on=["Accession_Code", "Clock"]).merge(pearson, on=["Accession_Code", "Clock"])
        assert merged.empty

    def test_clock_lookup_is_case_insensitive(self):
        from methylcurate.tools.clocks.inference import compute_mae

        result = compute_mae(self._make_prediction_df(), self.extraction_protocol, clocks=["Horvath2013"])
        row = result[result["Clock"] == "Horvath2013"]
        assert len(row) == 1
        assert row["MAE_score"].iloc[0] == pytest.approx(3.0)
