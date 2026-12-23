from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from forecast_evaluation import evaluate_forecasts


def paired_hac_test(a, b, lags=None):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if (
        a.ndim != 1 or a.size == 0
        or a.shape != b.shape
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Invalid paired scores")

    d = a - b
    n = len(d)

    if lags is None:
        lags = min(n - 1, int(4 * (n / 100) ** (2 / 9)))

    if (
        isinstance(lags, bool)
        or not isinstance(lags, (int, np.integer))
        or not 0 <= lags < n
    ):
        raise ValueError("Invalid HAC bandwidth")

    result = {
        "Mean Score Difference": float(d.mean()),
        "HAC Lags": lags,
        "HAC Std Error": np.nan,
        "Test Statistic": np.nan,
        "P-value": np.nan,
    }

    if n < 30 or np.all(d == d[0]):
        return result

    centered = d - d.mean()
    variance = np.dot(centered, centered) / n

    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)

        variance += (
            2 * weight
            * np.dot(centered[lag:], centered[:-lag]) / n
        )

    if not np.isfinite(variance) or variance <= 0:
        return result

    se = np.sqrt(variance / n)
    z = d.mean() / se

    result.update({
        "HAC Std Error": float(se),
        "Test Statistic": float(z),
        "P-value": float(2 * norm.sf(abs(z))),
    })

    return result


def compare_forecasts(forecasts):
    summary, scored = evaluate_forecasts(forecasts)
    results = []

    for confidence, group in scored.groupby("Confidence"):
        models = sorted(group["Model"].unique())

        status = summary[
            summary["Confidence"] == confidence
        ].set_index("Model")

        for metric, status_column in [
            ("Quantile Score", "VaR Score Status"),
            ("FZ0 Score", "FZ0 Score Status"),
        ]:
            for model_a, model_b in combinations(models, 2):
                a = group[
                    group["Model"] == model_a
                ].sort_values("Observation")[metric].to_numpy()

                b = group[
                    group["Model"] == model_b
                ].sort_values("Observation")[metric].to_numpy()

                statuses = [
                    status.loc[model_a, status_column],
                    status.loc[model_b, status_column],
                ]

                row = {
                    "Confidence": confidence,
                    "Score": metric,
                    "Model A": model_a,
                    "Model B": model_b,
                    "Observations": len(a),
                    "Mean Score Difference": np.nan,
                    "HAC Lags": np.nan,
                    "HAC Std Error": np.nan,
                    "Test Statistic": np.nan,
                    "P-value": np.nan,
                    "Verdict": "NOT EVALUABLE",
                }

                if "UNRELIABLE FIT" in statuses:
                    row["Verdict"] = "UNRELIABLE FIT"

                elif (
                    all(s == "EVALUABLE" for s in statuses)
                    and len(a) * (100 - confidence) / 100 >= 10
                ):
                    row.update(paired_hac_test(a, b))

                results.append(row)

    if not results:
        raise ValueError("At least two models are required")

    comparison = pd.DataFrame(results)

    valid = comparison["P-value"].notna()

    adjusted = multipletests(
        comparison["P-value"].fillna(1).to_numpy(),
        method="holm",
    )[1]

    comparison["Holm P-value"] = np.where(
        valid, adjusted, np.nan
    )

    comparison["Statistically Favored Model"] = None

    for i in comparison.index[valid]:
        if comparison.loc[i, "Holm P-value"] < .05:
            comparison.loc[i, "Verdict"] = "REJECTED"

            comparison.loc[i, "Statistically Favored Model"] = (
                comparison.loc[i, "Model A"]
                if comparison.loc[i, "Mean Score Difference"] < 0
                else comparison.loc[i, "Model B"]
            )
        else:
            comparison.loc[i, "Verdict"] = "NOT REJECTED"

    return comparison


if __name__ == "__main__":
    forecasts = pd.read_csv("advanced_backtest_forecasts.csv")
    comparison = compare_forecasts(forecasts)

    print(comparison.to_string(index=False))
    print("\nTotal comparisons:", len(comparison))
    print("\nVerdicts:")
    print(comparison["Verdict"].value_counts())
