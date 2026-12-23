"""Descriptive model ranking stability across regime definitions."""

import numpy as np
import pandas as pd


def evaluate_ranking_stability(results):
    """Rank models within matched regime configurations."""

    required = {
        "Confidence", "Model", "Regime",
        "Volatility Window", "Calibration Window",
        "Mean Quantile Score", "Mean FZ0 Score",
        "Fit Status", "FZ0 Status",
    }

    if results.empty or not required.issubset(results.columns):
        raise ValueError("Incomplete sensitivity results")

    keys = [
        "Confidence", "Regime",
        "Volatility Window", "Calibration Window",
    ]

    if results.duplicated(keys + ["Model"]).any():
        raise ValueError("Duplicate model configuration")

    models = set(results["Model"])
    ranked = []

    for _, group in results.groupby(keys):

        for metric, status, score in [
            ("Quantile", "Fit Status", "Mean Quantile Score"),
            ("FZ0", "FZ0 Status", "Mean FZ0 Score"),
        ]:
            data = group.copy()

            eligible = (
                data[status].eq("EVALUABLE")
                & np.isfinite(data[score])
            )

            complete = (
                set(data["Model"]) == models
                and eligible.all()
            )

            data["Score Type"] = metric
            data["Score"] = data[score]
            data["Rank"] = np.nan
            data["Complete Comparison"] = complete

            if complete:
                data["Rank"] = data[score].rank(
                    method="average",
                    ascending=True,
                )

            data["First Place Credit"] = np.nan

            if complete:
                winners = data[score].eq(data[score].min())

                data["First Place Credit"] = (
                    winners.astype(float) / winners.sum()
                )

            ranked.append(data[
                keys + [
                    "Model", "Score Type", "Score",
                    "Rank", "Complete Comparison",
                    "First Place Credit",
                ]
            ])

    rankings = pd.concat(ranked, ignore_index=True)

    summaries = []

    for keys, group in rankings.groupby([
        "Confidence", "Regime", "Model", "Score Type"
    ]):
        confidence, regime, model, metric = keys

        valid = group[group["Complete Comparison"]]
        count = len(valid)

        summaries.append({
            "Confidence": confidence,
            "Regime": regime,
            "Model": model,
            "Score Type": metric,
            "Configurations": len(group),
            "Complete Comparisons": count,
            "Mean Rank": valid["Rank"].mean(),
            "Best Rank": valid["Rank"].min(),
            "Worst Rank": valid["Rank"].max(),
            "First Place Share (%)":
                100 * valid["First Place Credit"].mean()
                if count else np.nan,
        })

    return pd.DataFrame(summaries), rankings
