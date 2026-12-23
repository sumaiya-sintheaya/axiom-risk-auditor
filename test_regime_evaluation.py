import numpy as np
import pandas as pd
import pytest

from regime_evaluation import evaluate_by_regime


def forecasts():
    return pd.DataFrame([
        {
            "Observation": i,
            "Model": model,
            "Confidence": confidence,
            "Actual Loss (return)": loss,
            "VaR (return)": .02,
            "ES (return)": .04,
            "GARCH Convergence Flag": flag,
        }
        for confidence in [95, 99]
        for model, flag in [
            ("Normal", np.nan),
            ("GARCH", 0),
        ]
        for i, loss in enumerate([
            .01, .03, -.01, .05, .01, .04
        ])
    ])


def regimes():
    return pd.DataFrame({
        "Observation": range(6),
        "Regime": [
            "Low", "Low", "Normal",
            "Normal", "High", "High",
        ],
        "Annualized Volatility": [
            .1, .1, .2, .2, .4, .4
        ],
    })


def test_complete_evaluation():
    summary, data = evaluate_by_regime(
        forecasts(), regimes()
    )

    assert len(summary) == 12
    assert len(data) == 24
    assert (summary["Observations"] == 2).all()


def test_breach_rates():
    summary, _ = evaluate_by_regime(
        forecasts(), regimes()
    )

    assert (summary["Breaches"] == 1).all()
    assert (summary["Observed (%)"] == 50).all()


def test_expected_breaches():
    summary, _ = evaluate_by_regime(
        forecasts(), regimes()
    )

    rows = summary[summary["Confidence"] == 95]

    assert np.allclose(
        rows["Expected Breaches"], .1
    )


def test_volatility_units():
    summary, _ = evaluate_by_regime(
        forecasts(), regimes()
    )

    high = summary[summary["Regime"] == "High"]

    assert np.allclose(
        high["Mean Annualized Volatility (%)"], 40
    )


def test_sparse_sample_warning():
    summary, _ = evaluate_by_regime(
        forecasts(), regimes()
    )

    assert (
        summary["Sample Warning"]
        == "SPARSE EXPECTED BREACHES"
    ).all()


def test_missing_regime():
    with pytest.raises(ValueError):
        evaluate_by_regime(
            forecasts(), regimes().iloc[:-1]
        )


def test_duplicate_regime():
    data = regimes()

    with pytest.raises(ValueError):
        evaluate_by_regime(
            forecasts(),
            pd.concat([data, data.iloc[:1]])
        )


def test_invalid_regime():
    data = regimes()
    data.loc[0, "Regime"] = "Unknown"

    with pytest.raises(ValueError):
        evaluate_by_regime(forecasts(), data)


def test_unavailable_excluded():
    data = regimes()
    data.loc[0, "Regime"] = "Unavailable"

    _, scored = evaluate_by_regime(
        forecasts(), data
    )

    assert len(scored) == 20


def test_nonconverged_forecast():
    data = forecasts()

    index = data[data["Model"] == "GARCH"].index[0]
    data.loc[index, "GARCH Convergence Flag"] = 1

    summary, _ = evaluate_by_regime(
        data, regimes()
    )

    assert (
        summary["Fit Status"] == "UNRELIABLE FIT"
    ).sum() == 1


def test_invalid_volatility():
    data = regimes()
    data.loc[0, "Annualized Volatility"] = -1

    with pytest.raises(ValueError):
        evaluate_by_regime(forecasts(), data)


def test_order_independence():
    first, _ = evaluate_by_regime(
        forecasts(), regimes()
    )

    second, _ = evaluate_by_regime(
        forecasts().sample(frac=1, random_state=42),
        regimes().sample(frac=1, random_state=42),
    )

    pd.testing.assert_frame_equal(first, second)
