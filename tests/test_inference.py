import inspect

import pandas as pd
import pytest
from scipy import stats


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
