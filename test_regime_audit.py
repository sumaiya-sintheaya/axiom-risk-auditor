import numpy as np
import pandas as pd
import pytest

from regime_audit import run_regime_audit


def sample():
    rng = np.random.default_rng(42)

    historical = pd.Series(
        rng.normal(0, .01, 400),
        index=pd.bdate_range("2021-01-01", periods=400),
    )

    forecasts = pd.DataFrame([
        {
            "Observation": i,
            "Date": historical.index[i],
            "Model": "Normal",
            "Confidence": 95,
            "Actual Loss (return)": -historical.iloc[i],
            "VaR (return)": .02,
            "ES (return)": .04,
            "GARCH Convergence Flag": np.nan,
        }
        for i in range(252, 400)
    ])

    return historical, forecasts


def test_complete_audit():
    historical, forecasts = sample()

    summary, scored, regimes, diagnostics, correlations = (
        run_regime_audit(historical, forecasts)
    )

    assert len(scored) == 148
    assert len(regimes) == 400
    assert len(diagnostics) == 9
    assert len(correlations) == 60
    assert summary["Observations"].sum() == 148


def test_incorrect_loss():
    historical, forecasts = sample()

    forecasts.loc[0, "Actual Loss (return)"] += .01

    with pytest.raises(ValueError, match="losses"):
        run_regime_audit(historical, forecasts)


def test_incorrect_date():
    historical, forecasts = sample()

    forecasts.loc[0, "Date"] += pd.Timedelta(days=1)

    with pytest.raises(ValueError, match="dates"):
        run_regime_audit(historical, forecasts)


def test_invalid_position():
    historical, forecasts = sample()

    forecasts.loc[0, "Observation"] = 500

    with pytest.raises(ValueError, match="positions"):
        run_regime_audit(historical, forecasts)


def test_unsorted_history():
    historical, forecasts = sample()

    with pytest.raises(ValueError, match="index"):
        run_regime_audit(
            historical.iloc[::-1], forecasts
        )


def test_duplicate_dates():
    historical, forecasts = sample()

    historical = pd.concat([
        historical, historical.iloc[-1:]
    ])

    with pytest.raises(ValueError, match="index"):
        run_regime_audit(historical, forecasts)


def test_missing_alignment_column():
    historical, forecasts = sample()

    with pytest.raises(ValueError, match="columns"):
        run_regime_audit(
            historical, forecasts.drop(columns="Date")
        )
