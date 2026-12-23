"""Historical regime audit with forecast alignment checks."""

import numpy as np
import pandas as pd

from market_regimes import classify_regimes
from regime_evaluation import evaluate_by_regime
from volatility_diagnostics import diagnose_volatility


def run_regime_audit(historical, forecasts):
    """Validate historical alignment before regime evaluation."""

    if not isinstance(historical, pd.Series):
        raise ValueError("Historical returns must be a Series")

    if (
        historical.index.has_duplicates
        or not historical.index.is_monotonic_increasing
    ):
        raise ValueError("Invalid historical index")

    values = historical.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Invalid historical returns")

    required = {
        "Observation",
        "Date",
        "Actual Loss (return)",
    }

    if not required.issubset(forecasts.columns):
        raise ValueError("Missing forecast alignment columns")

    positions = pd.to_numeric(
        forecasts["Observation"], errors="raise"
    ).to_numpy(dtype=float)

    if (
        not np.isfinite(positions).all()
        or np.any(positions != np.floor(positions))
        or np.any(positions < 0)
        or np.any(positions >= len(values))
    ):
        raise ValueError("Invalid forecast positions")

    positions = positions.astype(int)

    actual = pd.to_numeric(
        forecasts["Actual Loss (return)"],
        errors="raise",
    ).to_numpy()

    if not np.allclose(
        actual,
        -values[positions],
        rtol=1e-10,
        atol=1e-12,
    ):
        raise ValueError("Historical losses do not match forecasts")

    dates = pd.to_datetime(
        forecasts["Date"], errors="raise"
    ).to_numpy(dtype="datetime64[D]")

    expected_dates = pd.to_datetime(
        historical.index
    ).to_numpy(dtype="datetime64[D]")[positions]

    if not np.array_equal(dates, expected_dates):
        raise ValueError("Historical dates do not match forecasts")

    regimes = classify_regimes(values)

    summary, scored = evaluate_by_regime(
        forecasts, regimes
    )

    diagnostics, correlations = diagnose_volatility(values)

    return summary, scored, regimes, diagnostics, correlations


if __name__ == "__main__":
    from pathlib import Path

    path = Path(
        "data_private/benchmark-20261204-153125/"
        "historical_returns.csv"
    )

    returns = pd.read_csv(
        path, index_col=0, parse_dates=True
    ).sort_index()

    historical = (
        returns[["SPY", "QQQ"]]
        @ np.array([0.5, 0.5])
    )

    forecasts = pd.read_csv(
        "advanced_backtest_forecasts.csv"
    )

    summary, scored, regimes, diagnostics, correlations = (
        run_regime_audit(historical, forecasts)
    )

    print("\n--- HISTORICAL ALIGNMENT VERIFIED ---")
    print(f"Historical observations: {len(historical):,}")
    print(f"Evaluated forecast records: {len(scored):,}")

    print("\n--- MARKET REGIME DISTRIBUTION ---")

    print(
        scored[["Observation", "Regime"]]
        .drop_duplicates()["Regime"]
        .value_counts()
        .to_string()
    )

    print("\n--- REGIME-SPECIFIC COVERAGE ---")

    print(summary[[
        "Model", "Confidence", "Regime",
        "Observations", "Breaches",
        "Expected (%)", "Observed (%)",
        "Coverage Gap (pp)",
    ]].round(4).to_string(index=False))

    print("\n--- VOLATILITY DIAGNOSTICS ---")
    print(diagnostics.to_string(index=False))
