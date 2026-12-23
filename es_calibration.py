import numpy as np
from scipy.stats import norm


def es_calibration_test(residuals, confidence=95, *, reliable=True, lags=None):
    """Asymptotic HAC test of mean VaR–ES residual calibration."""

    values = np.asarray(residuals, dtype=float)
    confidence = float(confidence)

    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Invalid calibration residuals")

    if not 0 < confidence < 100:
        raise ValueError("Invalid confidence level")

    n = len(values)
    alpha = (100 - confidence) / 100

    if lags is None:
        lags = min(n - 1, int(4 * (n / 100) ** (2 / 9)))

    if (
        isinstance(lags, bool)
        or not isinstance(lags, (int, np.integer))
        or not 0 <= lags < n
    ):
        raise ValueError("Invalid HAC bandwidth")

    result = {
        "ES HAC Lags": int(lags),
        "ES HAC Std Error (return)": np.nan,
        "ES HAC Z-statistic": np.nan,
        "ES HAC P-value": np.nan,
        "ES HAC CI Lower (return)": np.nan,
        "ES HAC CI Upper (return)": np.nan,
        "ES HAC Verdict": "NOT EVALUABLE",
        "ES HAC Note": "",
    }

    if not reliable:
        result["ES HAC Verdict"] = "UNRELIABLE FIT"
        result["ES HAC Note"] = "Nonconverged model fit"
        return result

    if n * alpha < 10:
        result["ES HAC Note"] = "Fewer than 10 expected tail observations"
        return result
    if np.all(values == values[0]):
        result["ES HAC Note"] = "Constant calibration residuals"
        return result
    mean = values.mean()
    centered = values - mean

    long_run_variance = np.dot(centered, centered) / n

    for lag in range(1, lags + 1):
        covariance = np.dot(centered[lag:], centered[:-lag]) / n

        weight = 1 - lag / (lags + 1)

        long_run_variance += 2 * weight * covariance

    if not np.isfinite(long_run_variance) or long_run_variance <= 0:
        result["ES HAC Note"] = "Long-run variance is not positive and finite"
        return result

    standard_error = np.sqrt(long_run_variance / n)

    z = mean / standard_error
    p = 2 * norm.sf(abs(z))
    critical = norm.ppf(0.975)

    result.update(
        {
            "ES HAC Std Error (return)": float(standard_error),
            "ES HAC Z-statistic": float(z),
            "ES HAC P-value": float(p),
            "ES HAC CI Lower (return)": float(mean - critical * standard_error),
            "ES HAC CI Upper (return)": float(mean + critical * standard_error),
            "ES HAC Verdict": ("REJECTED" if p < 0.05 else "NOT REJECTED"),
            "ES HAC Note": "Asymptotic joint VaR–ES residual test",
        }
    )

    return result
