"""Regime-specific descriptive forecast evaluation."""

import numpy as np
import pandas as pd

from forecast_evaluation import evaluate_forecasts


def evaluate_by_regime(forecasts, regimes):
    """Evaluate aligned forecasts within causal regimes."""

    _, scored = evaluate_forecasts(forecasts)

    required = {
        "Observation",
        "Regime",
        "Annualized Volatility",
    }

    if not required.issubset(regimes.columns):
        raise ValueError("Incomplete regime dataset")

    if regimes["Observation"].isna().any():
        raise ValueError("Missing regime observation")

    if regimes["Observation"].duplicated().any():
        raise ValueError("Duplicate regime observations")

    allowed = {"Low", "Normal", "High", "Unavailable"}

    if not regimes["Regime"].isin(allowed).all():
        raise ValueError("Invalid regime classification")

    data = scored.merge(
        regimes[list(required)],
        on="Observation",
        how="left",
        validate="many_to_one",
    )

    if data["Regime"].isna().any():
        raise ValueError("Forecast and regime samples do not align")

    data = data[data["Regime"] != "Unavailable"].copy()

    if data.empty:
        raise ValueError("No classified forecast observations")

    volatility = pd.to_numeric(
        data["Annualized Volatility"], errors="raise"
    )

    if not np.isfinite(volatility).all() or (volatility < 0).any():
        raise ValueError("Invalid regime volatility")

    data["Annualized Volatility"] = volatility

    data["Breach"] = (
        data["Actual Loss (return)"]
        > data["VaR (return)"]
    )

    results = []

    for (confidence, model, regime), group in data.groupby(
        ["Confidence", "Model", "Regime"]
    ):
        n = len(group)
        breaches = int(group["Breach"].sum())
        expected = 100 - confidence
        observed = 100 * breaches / n

        failures = int(
            group["GARCH Convergence Flag"]
            .fillna(0)
            .ne(0)
            .sum()
        )

        joint_valid = group["FZ0 Score"].notna().all()

        results.append({
            "Confidence": confidence,
            "Model": model,
            "Regime": regime,
            "Observations": n,
            "Breaches": breaches,
            "Expected Breaches": n * expected / 100,
            "Expected (%)": expected,
            "Observed (%)": observed,
            "Coverage Gap (pp)": observed - expected,
            "Mean Annualized Volatility (%)":
                100 * group["Annualized Volatility"].mean(),
            "Mean Quantile Score":
                group["Quantile Score"].mean(),
            "Mean FZ0 Score":
                group["FZ0 Score"].mean()
                if joint_valid else np.nan,
            "Nonconverged Forecasts": failures,
            "Fit Status":
                "UNRELIABLE FIT" if failures else "EVALUABLE",
            "FZ0 Status":
                "UNRELIABLE FIT" if failures
                else "EVALUABLE" if joint_valid
                else "NOT EVALUABLE",
            "Sample Warning":
                "SPARSE EXPECTED BREACHES"
                if n * expected / 100 < 5
                else "DESCRIPTIVE ONLY",
        })

    return pd.DataFrame(results), data
