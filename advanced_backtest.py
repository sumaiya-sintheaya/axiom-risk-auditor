import numpy as np
import pandas as pd

from scipy.stats import norm, t, chi2
from scipy.special import xlogy
from garch_engine import fit_garch
from garch_student_engine import fit_garch_student


def kupiec_test(hits, expected):
    n = len(hits)
    breaches = np.sum(hits)
    observed = breaches / n

    null_ll = xlogy(breaches, expected) + xlogy(n - breaches, 1 - expected)

    alternative_ll = xlogy(breaches, observed) + xlogy(n - breaches, 1 - observed)

    lr = max(0, 2 * (alternative_ll - null_ll))

    return chi2.sf(lr, 1)


def christoffersen_test(hits, expected):
    hits = np.asarray(hits, dtype=int)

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


def run_backtest(historical, window=252):
    historical = np.asarray(historical, dtype=float)

    if len(historical) <= window:
        raise ValueError("Insufficient historical data")

    levels = [95, 99]

    models = ["Normal", "Historical", "Student-t", "GARCH", "GARCH Student-t"]

    hits = {(name, level): [] for name in models for level in levels}

    for i in range(window, len(historical)):
        past = historical[i - window : i]
        actual_loss = -historical[i]

        mu = past.mean()
        sigma = past.std(ddof=1)

        fitted = fit_garch(past)

        forecast = fitted.forecast(horizon=1, reindex=False)

        garch_mu = float(fitted.params["mu"]) / 100

        garch_sigma = np.sqrt(forecast.variance.iloc[-1, 0]) / 100
        student_fit = fit_garch_student(past)

        student_forecast = student_fit.forecast(horizon=1, reindex=False)

        student_mu = float(student_fit.params["mu"]) / 100

        student_sigma = np.sqrt(student_forecast.variance.iloc[-1, 0]) / 100

        nu = float(student_fit.params["nu"])

        student_scale = np.sqrt((nu - 2) / nu)
        for level in levels:
            probability = level / 100
            z = norm.ppf(probability)

            thresholds = {
                "Normal": z * sigma - mu,
                "Historical": np.percentile(-past, level),
                "Student-t": sigma * np.sqrt(3 / 5) * t.ppf(probability, df=5) - mu,
                "GARCH": z * garch_sigma - garch_mu,
                "GARCH Student-t": student_sigma
                * student_scale
                * t.ppf(probability, df=nu)
                - student_mu,
            }

            for name, threshold in thresholds.items():
                hits[(name, level)].append(int(actual_loss > threshold))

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
                    "Verdict": ("REJECTED" if p < 0.05 else "NOT REJECTED"),
                }
            )

    return pd.DataFrame(results)


if __name__ == "__main__":
    from market_data import returns

    historical = returns.sort_index()[["SPY", "QQQ"]].to_numpy() @ np.array([0.5, 0.5])

    print("\n--- AXIOM ADVANCED BACKTEST ---")

    results = run_backtest(historical)

    print(results.to_string(index=False))

    results.to_csv("advanced_backtest_results.csv", index=False)

    print("\nBacktest results saved successfully.")
