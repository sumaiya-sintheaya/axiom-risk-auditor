"""Causal market volatility regime classification."""

import numpy as np
import pandas as pd


def classify_regimes(
    returns,
    volatility_window=20,
    calibration_window=126,
    annualization=252,
):
    """Classify regimes using strictly prior information."""

    values = np.asarray(returns, dtype=float)

    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Invalid historical returns")

    for parameter in (
        volatility_window,
        calibration_window,
        annualization,
    ):
        if not isinstance(parameter, (int, np.integer)):
            raise ValueError("Window parameters must be integers")

    if volatility_window < 2 or calibration_window < 2:
        raise ValueError("Windows must be at least two")

    if annualization <= 0:
        raise ValueError("Invalid annualization factor")

    if len(values) < volatility_window + calibration_window + 1:
        raise ValueError("Insufficient regime history")

    series = pd.Series(values)

    volatility = (
        series.rolling(volatility_window)
        .std(ddof=1)
        .shift(1)
        * np.sqrt(annualization)
    )

    reference = volatility.shift(1)

    lower = reference.rolling(
        calibration_window
    ).quantile(1 / 3)

    upper = reference.rolling(
        calibration_window
    ).quantile(2 / 3)

    valid = (
        volatility.notna()
        & lower.notna()
        & upper.notna()
    )

    regimes = pd.Series(
        "Unavailable",
        index=series.index,
        dtype=object,
    )

    regimes.loc[valid] = "Normal"

    regimes.loc[
        valid & (volatility < lower)
    ] = "Low"

    regimes.loc[
        valid & (volatility > upper)
    ] = "High"

    return pd.DataFrame({
        "Observation": np.arange(len(values)),
        "Annualized Volatility": volatility,
        "Lower Threshold": lower,
        "Upper Threshold": upper,
        "Regime": regimes,
    })
