import numpy as np
import pandas as pd

from scipy.stats import norm, t, chi2, binomtest
from scipy.special import xlogy
from es_calibration import es_calibration_test
from backtest import validate_history
from tail_forecasts import (
    normal_expected_shortfall,
    student_t_expected_shortfall,
    historical_expected_shortfall,
)


def _validate_hits(hits, expected):
    hits = np.asarray(hits)
    if hits.ndim != 1 or not len(hits) or not np.isin(hits, [0, 1]).all():
        raise ValueError("Hits must be a nonempty one-dimensional binary sequence")
    if not np.isfinite(expected) or not 0 < expected < 1:
        raise ValueError("Expected rate must be strictly between zero and one")
    return hits.astype(int)


def _verdict(p):
    if not np.isfinite(p):
        return "NOT EVALUABLE"
    return "REJECTED" if p < 0.05 else "NOT REJECTED"


def exact_coverage_diagnostics(hits, expected, reliable=True):
    """Finite-sample coverage diagnostics under an IID
    Bernoulli breach assumption.
    """
    hits = _validate_hits(hits, expected)

    n = len(hits)
    breaches = int(hits.sum())

    result = binomtest(
        breaches,
        n,
        p=expected,
        alternative="two-sided",
    )

    interval = result.proportion_ci(
        confidence_level=0.95,
        method="exact",
    )

    transitions = np.bincount(
        2 * hits[:-1] + hits[1:],
        minlength=4,
    )

    return {
        "Expected Breaches": n * expected,
        "Exact Coverage P-value": float(result.pvalue),
        "Coverage CI Lower (%)": interval.low * 100,
        "Coverage CI Upper (%)": interval.high * 100,
        "Transitions 00": int(transitions[0]),
        "Transitions 01": int(transitions[1]),
        "Transitions 10": int(transitions[2]),
        "Transitions 11": int(transitions[3]),
        "Exact Coverage Verdict": (
            _verdict(result.pvalue) if reliable else "UNRELIABLE FIT"
        ),
    }


def kupiec_test(hits, expected):
    hits = _validate_hits(hits, expected)
    n = len(hits)
    breaches = np.sum(hits)
    observed = breaches / n

    null_ll = xlogy(breaches, expected) + xlogy(n - breaches, 1 - expected)

    alternative_ll = xlogy(breaches, observed) + xlogy(n - breaches, 1 - observed)

    lr = max(0, 2 * (alternative_ll - null_ll))

    return chi2.sf(lr, 1)


def christoffersen_test(hits, expected):
    """Transition likelihoods conditional on the first hit.

    Return NaN when a previous-state row is absent; the regular asymptotic
    independence and conditional coverage tests are not reported in that case.
    """
    hits = _validate_hits(hits, expected)
    if len(hits) < 2:
        return np.nan, np.nan

    previous = hits[:-1]
    current = hits[1:]

    n00 = np.sum((previous == 0) & (current == 0))
    n01 = np.sum((previous == 0) & (current == 1))
    n10 = np.sum((previous == 1) & (current == 0))
    n11 = np.sum((previous == 1) & (current == 1))

    if n00 + n01 == 0 or n10 + n11 == 0:
        return np.nan, np.nan

    p01 = n01 / (n00 + n01)
    p11 = n11 / (n10 + n11)

    p = (n01 + n11) / (len(hits) - 1)

    independent_ll = xlogy(n00 + n10, 1 - p) + xlogy(n01 + n11, p)

    markov_ll = (
        xlogy(n00, 1 - p01) + xlogy(n01, p01) + xlogy(n10, 1 - p11) + xlogy(n11, p11)
    )

    target_ll = xlogy(n00 + n10, 1 - expected) + xlogy(n01 + n11, expected)

    lr_ind = max(0, 2 * (markov_ll - independent_ll))
    lr_cc = max(0, 2 * (markov_ll - target_ll))

    return chi2.sf(lr_ind, 1), chi2.sf(lr_cc, 2)


def run_backtest(historical, window=252, *, return_forecasts=False, allow_nonconverged=False):
    """One-day rolling forecasts; input returns must be chronological.

    The original summary is returned by default. Set return_forecasts=True
    for (summary, forecast diagnostics). Thresholds and realized losses are
    decimal returns, not dollars. Nonconverged GARCH fits are reported, not
    silently omitted; their model verdicts are marked unreliable when
    allow_nonconverged is explicitly enabled. The default remains strict.
    """
    from garch_engine import fit_garch
    from garch_student_engine import fit_garch_student

    dates = historical.index if isinstance(historical, pd.Series) else None
    historical = validate_history(historical, window)

    levels = [95, 99]

    models = ["Normal", "Historical", "Student-t", "GARCH", "GARCH Student-t"]

    hits = {(name, level): [] for name in models for level in levels}
    es_values = {key: [] for key in hits}

    es_residuals = {key: [] for key in hits}

    diagnostics = []
    nonconverged = {name: 0 for name in models}

    for i in range(window, len(historical)):
        past = historical[i - window : i]
        actual_loss = -historical[i]

        mu = past.mean()
        sigma = past.std(ddof=1)

        fitted = fit_garch(past, allow_nonconverged=True) if allow_nonconverged else fit_garch(past)

        forecast = fitted.forecast(horizon=1, reindex=False)

        garch_mu = float(fitted.params["mu"]) / 100

        garch_sigma = np.sqrt(forecast.variance.iloc[-1, 0]) / 100
        student_fit = fit_garch_student(past, allow_nonconverged=True) if allow_nonconverged else fit_garch_student(past)

        student_forecast = student_fit.forecast(horizon=1, reindex=False)

        student_mu = float(student_fit.params["mu"]) / 100

        student_sigma = np.sqrt(student_forecast.variance.iloc[-1, 0]) / 100

        nu = float(student_fit.params["nu"])

        if (
            not np.isfinite(
                [garch_mu, garch_sigma, student_mu, student_sigma, nu]
            ).all()
            or nu <= 2
        ):
            raise ValueError(f"Invalid GARCH forecast at observation {i}")
        if garch_sigma < 0 or student_sigma < 0:
            raise ValueError(f"Negative GARCH volatility at observation {i}")
        flags = {
            "GARCH": int(fitted.convergence_flag),
            "GARCH Student-t": int(student_fit.convergence_flag),
        }
        for name, flag in flags.items():
            nonconverged[name] += int(flag != 0)
        student_scale = np.sqrt((nu - 2) / nu)
        for level in levels:
            probability = level / 100
            z = norm.ppf(probability)

            thresholds = {
                "Normal": z * sigma - mu,
                "Historical": np.percentile(-past, level, method="linear"),
                "Student-t": sigma * np.sqrt(3 / 5) * t.ppf(probability, df=5) - mu,
                "GARCH": z * garch_sigma - garch_mu,
                "GARCH Student-t": student_sigma
                * student_scale
                * t.ppf(probability, df=nu)
                - student_mu,
            }
            tail_estimates = {
                "Normal": normal_expected_shortfall(mu, sigma, level),
                "Historical": historical_expected_shortfall(past, level),
                "Student-t": student_t_expected_shortfall(mu, sigma, 5, level),
                "GARCH": normal_expected_shortfall(garch_mu, garch_sigma, level),
                "GARCH Student-t": student_t_expected_shortfall(
                    student_mu, student_sigma, nu, level
                ),
            }
            for name, threshold in thresholds.items():
                if not np.isfinite(threshold):
                    raise ValueError(f"Nonfinite VaR for {name} at observation {i}")
                es = tail_estimates[name]

                if not np.isfinite(es):
                    raise ValueError(f"Nonfinite ES for {name} at observation {i}")
                breach = int(actual_loss > threshold)
                hits[(name, level)].append(breach)
                alpha = (100 - level) / 100

                residual = threshold + max(actual_loss - threshold, 0) / alpha - es

                if not np.isfinite(residual):
                    raise ValueError("Nonfinite ES calibration residual")

                es_values[(name, level)].append(es)
                es_residuals[(name, level)].append(residual)

                if return_forecasts:
                    diagnostics.append(
                        {
                            "Observation": i,
                            "Date": dates[i] if dates is not None else None,
                            "Training Start": dates[i - window]
                            if dates is not None
                            else i - window,
                            "Training End": dates[i - 1]
                            if dates is not None
                            else i - 1,
                            "Model": name,
                            "Confidence": level,
                            "VaR (return)": threshold,
                            "ES (return)": es,
                            "ES Calibration Residual (return)": residual,
                            "Actual Loss (return)": actual_loss,
                            "Breach": breach,
                            "GARCH Convergence Flag": flags.get(name),
                        }
                    )

        if (i - window + 1) % 100 == 0:
            print(f"Completed {i - window + 1} forecasts")

    results = []

    for level in levels:
        expected = 1 - level / 100

        for name in models:
            violations = hits[(name, level)]

            p = kupiec_test(violations, expected)
            p_ind, p_cc = christoffersen_test(violations, expected)

            results.append(
                {
                    "Model": name,
                    "Confidence": level,
                    "Observations": len(violations),
                    "Breaches": sum(violations),
                    "Expected (%)": expected * 100,
                    "Observed (%)": np.mean(violations) * 100,
                    "P-value": p,
                    "Independence P-value": p_ind,
                    "Conditional Coverage P-value": p_cc,
                    "Verdict": _verdict(p)
                    if not nonconverged[name]
                    else "UNRELIABLE FIT",
                    "Independence Verdict": _verdict(p_ind)
                    if not nonconverged[name]
                    else "UNRELIABLE FIT",
                    "Conditional Coverage Verdict": _verdict(p_cc)
                    if not nonconverged[name]
                    else "UNRELIABLE FIT",
                    "Nonconverged Forecasts": nonconverged[name],
                    "Mean ES (return)": np.mean(es_values[(name, level)]),
                    "Mean ES Calibration Residual (return)": np.mean(
                        es_residuals[(name, level)]
                    ),
                    "ES Diagnostic Status": (
                        "UNRELIABLE FIT" if nonconverged[name] else "DESCRIPTIVE ONLY"
                    ),
                    **es_calibration_test(
                        es_residuals[(name, level)],
                        confidence=level,
                        reliable=not nonconverged[name],
                    ),
                    **exact_coverage_diagnostics(
                        violations,
                        expected,
                        reliable=not nonconverged[name],
                    ),
                }
            )

    summary = pd.DataFrame(results)
    if return_forecasts:
        return summary, pd.DataFrame(diagnostics)
    return summary


if __name__ == "__main__":
    from market_data import returns

    historical = returns.sort_index()[["SPY", "QQQ"]] @ np.array([0.5, 0.5])

    print("\n--- AXIOM ADVANCED BACKTEST ---")

    results, forecasts = run_backtest(historical, return_forecasts=True)

    print(results.to_string(index=False))

    results.to_csv("advanced_backtest_results.csv", index=False)

    forecasts.to_csv("advanced_backtest_forecasts.csv", index=False)
    print("\nBacktest results and forecast diagnostics saved successfully.")
