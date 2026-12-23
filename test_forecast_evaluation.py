import numpy as np
import pandas as pd
import pytest

from forecast_evaluation import evaluate_forecasts


def sample():
    return pd.DataFrame([
        {
            "Observation": i,
            "Model": model,
            "Confidence": confidence,
            "Actual Loss (return)": loss,
            "VaR (return)": var,
            "ES (return)": .04,
            "GARCH Convergence Flag": flag,
        }
        for confidence in [95, 99]
        for model, var, flag in [
            ("Normal", .02, np.nan),
            ("GARCH", .025, 0),
        ]
        for i, loss in enumerate([.01, .03, -.01])
    ])


def test_complete_evaluation():
    summary, scored = evaluate_forecasts(sample())

    assert len(summary) == 4
    assert len(scored) == 12
    assert summary["VaR Rank"].notna().all()
    assert summary["FZ0 Rank"].notna().all()
    assert (summary["Observations"] == 3).all()


def test_order_independence():
    original, _ = evaluate_forecasts(sample())

    shuffled, _ = evaluate_forecasts(
        sample().sample(frac=1, random_state=42)
    )

    pd.testing.assert_frame_equal(original, shuffled)


def test_missing_observation():
    with pytest.raises(ValueError):
        evaluate_forecasts(sample().drop(index=1))


def test_duplicate_observation():
    data = sample()

    with pytest.raises(ValueError):
        evaluate_forecasts(pd.concat([data, data.iloc[:1]]))


def test_inconsistent_actual_loss():
    data = sample()
    data.loc[0, "Actual Loss (return)"] = .09

    with pytest.raises(ValueError):
        evaluate_forecasts(data)


def test_missing_model_confidence():
    data = sample()
    data = data.drop(index=[0, 1, 2])

    with pytest.raises(ValueError):
        evaluate_forecasts(data)


def test_unreliable_fit_excluded():
    data = sample()
    data.loc[3, "GARCH Convergence Flag"] = 1

    summary, _ = evaluate_forecasts(data)

    row = summary[
        (summary["Model"] == "GARCH")
        & (summary["Confidence"] == 95)
    ].iloc[0]

    assert row["FZ0 Score Status"] == "UNRELIABLE FIT"
    assert np.isnan(row["FZ0 Rank"])
    assert np.isnan(row["VaR Rank"])


def test_missing_garch_flag():
    data = sample()
    data.loc[3, "GARCH Convergence Flag"] = np.nan

    with pytest.raises(ValueError):
        evaluate_forecasts(data)


def test_incoherent_es():
    data = sample()
    data.loc[0, "ES (return)"] = .001

    with pytest.raises(ValueError):
        evaluate_forecasts(data)


def test_fz0_domain():
    data = sample()
    data.loc[0, "VaR (return)"] = 0

    summary, _ = evaluate_forecasts(data)

    row = summary[
        (summary["Model"] == "Normal")
        & (summary["Confidence"] == 95)
    ].iloc[0]

    assert row["FZ0 Score Status"] == "NOT EVALUABLE"
    assert np.isnan(row["FZ0 Rank"])
    assert np.isfinite(row["VaR Rank"])
