"""Tests for clock_models.py shared utilities and class behavior."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORTICALAGE_PKL = PROJECT_ROOT / "data" / "corticalage_model.pkl"
PCBRAINAGE_PKL = PROJECT_ROOT / "data" / "pcbrainage_model.pkl"


class TestImputeClockData:
    def test_aligns_and_imputes_missing_columns(self):
        from methylcurate.tools.clocks.clock_models import _impute_clock_data

        required = ["cg001", "cg002", "cg003"]
        dnam = pd.DataFrame(
            {"cg001": [0.5, 0.6], "cg003": [0.8, 0.9]},
            index=["S1", "S2"],
        )
        default_imp = pd.DataFrame(
            {"cg001": [0.55], "cg002": [0.70], "cg003": [0.85]},
            index=["ref"],
        )
        result = _impute_clock_data(required, dnam, default_imp)
        assert result.shape == (2, 3)
        assert result.dtype == np.float32
        assert not np.isnan(result).any()
        assert result[0, 1] == pytest.approx(0.70)

    def test_raises_when_no_imputation_available(self):
        from methylcurate.tools.clocks.clock_models import _impute_clock_data

        required = ["cg001", "cg999"]
        dnam = pd.DataFrame({"cg001": [0.5]}, index=["S1"])
        with pytest.raises(ValueError, match="no imputation reference"):
            _impute_clock_data(required, dnam, None)

    def test_user_imputation_overrides_default(self):
        from methylcurate.tools.clocks.clock_models import _impute_clock_data

        required = ["cg001", "cg002"]
        dnam = pd.DataFrame({"cg001": [0.5]}, index=["S1"])
        default_imp = pd.DataFrame(
            {"cg001": [0.1], "cg002": [0.2]},
            index=["ref"],
        )
        user_imp = pd.DataFrame(
            {"cg001": [0.9], "cg002": [0.8]},
            index=["ref"],
        )
        result = _impute_clock_data(required, dnam, default_imp, user_imputation=user_imp)
        assert result[0, 1] == pytest.approx(0.8)


def _synthetic_dnam(model, n_samples=3, n_cpgs=5):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        rng.random((n_samples, n_cpgs)),
        columns=model.required_cpgs[:n_cpgs],
        index=[f"S{i}" for i in range(n_samples)],
    )


@pytest.mark.skipif(not CORTICALAGE_PKL.is_file(), reason="corticalage_model.pkl not built (run scripts/build_clock_models.py)")
class TestCorticalAgeModelPickle:
    def test_load_state_restores_model(self):
        from methylcurate.tools.clocks.clock_models import CorticalAge

        model = CorticalAge.load_state(CORTICALAGE_PKL)
        assert len(model.required_cpgs) == 347
        assert model.required_cpgs == model.coefs.index.tolist()
        assert model.intercept == pytest.approx(0.577682570446177)
        imputation = pd.Series(model.default_imputation.iloc[0]).reindex(model.required_cpgs)
        assert not imputation.isna().any()

    def test_predict_on_synthetic_data(self):
        from methylcurate.tools.clocks.clock_models import CorticalAge

        model = CorticalAge.load_state(CORTICALAGE_PKL)
        prediction = model.predict(_synthetic_dnam(model))
        assert isinstance(prediction, pd.Series)
        assert prediction.name == "corticalage"
        assert list(prediction.index) == ["S0", "S1", "S2"]
        assert np.isfinite(prediction).all()


@pytest.mark.skipif(not PCBRAINAGE_PKL.is_file(), reason="pcbrainage_model.pkl not built (run scripts/build_clock_models.py)")
class TestPCBrainAgeModelPickle:
    def test_load_state_restores_model(self):
        from methylcurate.tools.clocks.clock_models import PCBrainAge

        model = PCBrainAge.load_state(PCBRAINAGE_PKL)
        assert len(model.required_cpgs) == 357_852
        assert model.rotation.shape == (357_852, 15)
        assert len(model.coefs) == 15
        assert model.intercept == pytest.approx(48.01205)
        imputation = pd.Series(model.default_imputation.iloc[0]).reindex(model.required_cpgs)
        assert not imputation.isna().any()

    def test_predict_on_synthetic_data(self):
        from methylcurate.tools.clocks.clock_models import PCBrainAge

        model = PCBrainAge.load_state(PCBRAINAGE_PKL)
        prediction = model.predict(_synthetic_dnam(model))
        assert isinstance(prediction, pd.Series)
        assert prediction.name == "pcbrainage"
        assert list(prediction.index) == ["S0", "S1", "S2"]
        assert np.isfinite(prediction).all()
