"""Sensitivity analysis of causal market regime definitions."""

from itertools import product

import numpy as np
import pandas as pd

from market_regimes import classify_regimes
from regime_evaluation import evaluate_by_regime


def evaluate_sensitivity(
    historical,
    forecasts,
    volatility_windows=(10, 20, 40),
    calibration_windows=(63, 126, 252),
):
    """Compare regime definitions over a common forecast sample."""

    configurations = list(product(
        volatility_windows,
        calibration_windows,
    ))

    if not configurations:
        raise ValueError("No sensitivity configurations")

    if len(set(configurations)) != len(configurations):
        raise ValueError("Duplicate configurations")

    classifications = {}
    common = set(forecasts["Observation"])

    for volatility, calibration in configurations:
        regimes = classify_regimes(
            historical,
            volatility_window=volatility,
            calibration_window=calibration,
        )

        classifications[(volatility, calibration)] = regimes

        eligible = set(
            regimes.loc[
                regimes["Regime"] != "Unavailable",
                "Observation",
            ]
        )

        common &= eligible

    if not common:
        raise ValueError("No common forecast sample")

    aligned = forecasts[
        forecasts["Observation"].isin(common)
    ].copy()

    results = []
    assignments = []

    for volatility, calibration in configurations:

        regimes = classifications[
            (volatility, calibration)
        ]

        summary, scored = evaluate_by_regime(
            aligned, regimes
        )

        summary["Volatility Window"] = volatility
        summary["Calibration Window"] = calibration
        summary["Common Sample Size"] = len(common)

        results.append(summary)

        assignment = scored[[
            "Observation", "Regime"
        ]].drop_duplicates().copy()

        assignment["Volatility Window"] = volatility
        assignment["Calibration Window"] = calibration

        assignments.append(assignment)

    return (
        pd.concat(results, ignore_index=True),
        pd.concat(assignments, ignore_index=True),
    )


def summarize_robustness(results):
    """Summarize descriptive sensitivity across configurations."""

    rows = []

    for keys, group in results.groupby(
        ["Confidence", "Model", "Regime"]
    ):
        confidence, model, regime = keys

        reliable = group[
            group["Fit Status"] == "EVALUABLE"
        ]

        joint = reliable[
            reliable["FZ0 Status"] == "EVALUABLE"
        ]

        rows.append({
            "Confidence": confidence,
            "Model": model,
            "Regime": regime,
            "Configurations": len(group),
            "Reliable Configurations": len(reliable),
            "Minimum Observations":
                group["Observations"].min(),
            "Maximum Observations":
                group["Observations"].max(),
            "Minimum Breach Rate (%)":
                reliable["Observed (%)"].min(),
            "Maximum Breach Rate (%)":
                reliable["Observed (%)"].max(),
            "Mean Absolute Coverage Gap (pp)":
                reliable["Coverage Gap (pp)"].abs().mean(),
            "Minimum Quantile Score":
                reliable["Mean Quantile Score"].min(),
            "Maximum Quantile Score":
                reliable["Mean Quantile Score"].max(),
            "Minimum FZ0 Score":
                joint["Mean FZ0 Score"].min(),
            "Maximum FZ0 Score":
                joint["Mean FZ0 Score"].max(),
        })

    return pd.DataFrame(rows)
