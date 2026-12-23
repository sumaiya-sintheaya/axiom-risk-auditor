import numpy as np
import pytest

from statsmodels.api import OLS
from statsmodels.stats.sandwich_covariance import cov_hac

from es_calibration import es_calibration_test


def test_hac_against_statsmodels():
    rng = np.random.default_rng(42)

    errors = rng.normal(0, 0.01, 500)
    residuals = np.empty_like(errors)
    residuals[0] = errors[0]

    for i in range(1, len(errors)):
        residuals[i] = 0.6 * residuals[i - 1] + errors[i]

    fitted = OLS(residuals, np.ones((len(residuals), 1))).fit()

    for lags in [0, 3, 8]:
        covariance = cov_hac(
            fitted,
            nlags=lags,
            use_correction=False,
        )

        expected = np.sqrt(covariance[0, 0])

        result = es_calibration_test(residuals, lags=lags)

        assert result["ES HAC Std Error (return)"] == pytest.approx(expected, rel=1e-10)


def test_zero_mean():
    residuals = np.tile([-0.01, 0.01], 200)

    result = es_calibration_test(residuals, lags=0)

    assert result["ES HAC P-value"] == pytest.approx(1)
    assert result["ES HAC Verdict"] == "NOT REJECTED"


def test_biased_residuals():
    residuals = np.tile([0.01, 0.02], 200)

    result = es_calibration_test(residuals, lags=0)

    assert result["ES HAC Verdict"] == "REJECTED"
    assert result["ES HAC CI Lower (return)"] > 0


def test_sparse_tail():
    result = es_calibration_test(np.zeros(100), confidence=99)

    assert result["ES HAC Verdict"] == "NOT EVALUABLE"
    assert np.isnan(result["ES HAC P-value"])


def test_unreliable_fit():
    result = es_calibration_test(np.zeros(400), reliable=False)

    assert result["ES HAC Verdict"] == "UNRELIABLE FIT"
    assert np.isnan(result["ES HAC P-value"])


def test_constant_residuals():
    result = es_calibration_test(np.full(400, 0.1))

    assert result["ES HAC Verdict"] == "NOT EVALUABLE"


def test_invalid_residuals():
    for residuals in [[], [np.nan], [[0.01, 0.02]]]:
        with pytest.raises(ValueError):
            es_calibration_test(residuals)


def test_invalid_confidence():
    with pytest.raises(ValueError):
        es_calibration_test([0.01, 0.02], 100)


def test_invalid_lags():
    for lags in [-1, 3, 1.5, True]:
        with pytest.raises(ValueError):
            es_calibration_test([0.01, 0.02, 0.03], lags=lags)


def test_default_bandwidth():
    result = es_calibration_test(np.tile([-0.01, 0.01], 200))

    expected = int(4 * (400 / 100) ** (2 / 9))

    assert result["ES HAC Lags"] == expected
