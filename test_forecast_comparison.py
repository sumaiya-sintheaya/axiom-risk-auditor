import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from scipy.stats import norm
from statsmodels.stats.sandwich_covariance import cov_hac

import forecast_comparison as fc


def sample():
    return pd.DataFrame([
        {
            "Observation": i,
            "Model": model,
            "Confidence": confidence,
            "Actual Loss (return)": loss,
            "VaR (return)": var,
            "ES (return)": .04,
            "GARCH Convergence Flag": flag,
        }
        for confidence in [95, 99]
        for model, var, flag in [
            ("Normal", .02, np.nan),
            ("GARCH", .025, 0),
        ]
        for i, loss in enumerate(
            np.tile([.01, .03, -.01], 400)
        )
    ])


def test_against_statsmodels():
    rng = np.random.default_rng(42)
    a = rng.normal(.1, 1, 300)
    b = rng.normal(0, 1, 300)
    d = a - b

    fitted = sm.OLS(d, np.ones((len(d), 1))).fit()

    expected_se = np.sqrt(
        cov_hac(fitted, nlags=6, use_correction=False)[0, 0]
    )

    result = fc.paired_hac_test(a, b, lags=6)

    assert result["HAC Std Error"] == pytest.approx(expected_se)
    assert result["P-value"] == pytest.approx(
        2 * norm.sf(abs(d.mean() / expected_se))
    )


def test_reversing_models():
    a = np.arange(100, dtype=float)
    b = np.zeros(100)

    ab = fc.paired_hac_test(a, b)
    ba = fc.paired_hac_test(b, a)

    assert ab["Test Statistic"] == pytest.approx(
        -ba["Test Statistic"]
    )

    assert ab["P-value"] == pytest.approx(ba["P-value"])


def test_identical_scores():
    result = fc.paired_hac_test(np.ones(100), np.ones(100))
    assert np.isnan(result["P-value"])


def test_insufficient_sample():
    result = fc.paired_hac_test([1, 2, 3], [2, 1, 3])
    assert np.isnan(result["P-value"])


def test_invalid_bandwidth():
    with pytest.raises(ValueError):
        fc.paired_hac_test(np.ones(100), np.zeros(100), lags=100)


def test_mismatched_scores():
    with pytest.raises(ValueError):
        fc.paired_hac_test([1, 2], [1])


def test_nonfinite_scores():
    with pytest.raises(ValueError):
        fc.paired_hac_test([1, np.nan], [1, 2])


def test_complete_comparisons():
    result = fc.compare_forecasts(sample())

    assert len(result) == 4
    assert (result["Observations"] == 1200).all()
    assert (result["Holm P-value"] >= result["P-value"]).all()


def test_holm_correction(monkeypatch):
    pvalues = iter([.004, .01, .06, .8])

    def fake_test(a, b):
        return {
            "Mean Score Difference": -.01,
            "P-value": next(pvalues),
        }

    monkeypatch.setattr(fc, "paired_hac_test", fake_test)

    result = fc.compare_forecasts(sample())

    np.testing.assert_allclose(
        result["Holm P-value"],
        [.016, .03, .12, .8],
    )

    assert (result["Verdict"] == "REJECTED").sum() == 2


def test_unreliable_comparison():
    data = sample()

    data.loc[
        data["Model"].eq("GARCH"),
        "GARCH Convergence Flag"
    ] = 1

    result = fc.compare_forecasts(data)

    assert result["Verdict"].eq("UNRELIABLE FIT").all()
    assert result["Holm P-value"].isna().all()


def test_insufficient_expected_tail():
    data = sample()
    data = data[data["Observation"] < 100]

    result = fc.compare_forecasts(data)

    assert result["Verdict"].eq("NOT EVALUABLE").all()
