import numpy as np
import pandas as pd
import pytest

from regime_sensitivity import (
    evaluate_sensitivity,
    summarize_robustness,
)
from market_regimes import classify_regimes
from regime_evaluation import evaluate_by_regime


def sample():
    rng = np.random.default_rng(42)

    historical = rng.normal(0, .01, 500)

    forecasts = pd.DataFrame([
        {
            "Observation": i,
            "Model": model,
            "Confidence": confidence,
            "Actual Loss (return)": -historical[i],
            "VaR (return)": var,
            "ES (return)": .04,
            "GARCH Convergence Flag": flag,
        }
        for confidence in [95, 99]
        for model, var, flag in [
            ("Normal", .02, np.nan),
            ("GARCH", .025, 0),
        ]
        for i in range(252, 500)
    ])

    return historical, forecasts


def test_nine_configurations():
    historical, forecasts = sample()

    results, assignments = evaluate_sensitivity(
        historical, forecasts
    )

    assert len(results[[
        "Volatility Window",
        "Calibration Window",
    ]].drop_duplicates()) == 9


def test_common_sample_size():
    historical, forecasts = sample()

    results, assignments = evaluate_sensitivity(
        historical, forecasts
    )

    assert (
        results["Common Sample Size"] == 208
    ).all()

    assert len(assignments) == 9 * 208


def test_identical_observations():
    historical, forecasts = sample()

    _, assignments = evaluate_sensitivity(
        historical, forecasts
    )

    expected = set(range(292, 500))

    for _, group in assignments.groupby([
        "Volatility Window",
        "Calibration Window",
    ]):
        assert set(group["Observation"]) == expected


def test_no_duplicate_assignments():
    historical, forecasts = sample()

    _, assignments = evaluate_sensitivity(
        historical, forecasts
    )

    assert not assignments.duplicated([
        "Observation",
        "Volatility Window",
        "Calibration Window",
    ]).any()


def test_baseline_consistency():
    historical, forecasts = sample()

    results, _ = evaluate_sensitivity(
        historical, forecasts
    )

    baseline = results[
        (results["Volatility Window"] == 20)
        & (results["Calibration Window"] == 126)
    ]

    expected, _ = evaluate_by_regime(
        forecasts[forecasts["Observation"] >= 292],
        classify_regimes(historical),
    )

    pd.testing.assert_frame_equal(
        baseline[expected.columns].reset_index(drop=True),
        expected.reset_index(drop=True),
    )


def test_robustness_summary():
    historical, forecasts = sample()

    results, _ = evaluate_sensitivity(
        historical, forecasts
    )

    summary = summarize_robustness(results)

    assert len(summary) == 12

    assert (
        summary["Minimum Breach Rate (%)"]
        <= summary["Maximum Breach Rate (%)"]
    ).all()


def test_observation_accounting():
    historical, forecasts = sample()

    results, _ = evaluate_sensitivity(
        historical, forecasts
    )

    counts = results.groupby([
        "Volatility Window",
        "Calibration Window",
        "Confidence",
        "Model",
    ])["Observations"].sum()

    assert (counts == 208).all()


def test_unreliable_fits_excluded():
    historical, forecasts = sample()

    results, _ = evaluate_sensitivity(
        historical, forecasts
    )

    mask = results["Model"] == "GARCH"

    results.loc[mask, "Fit Status"] = "UNRELIABLE FIT"

    summary = summarize_robustness(results)

    garch = summary[summary["Model"] == "GARCH"]

    assert (garch["Reliable Configurations"] == 0).all()
    assert garch["Minimum Breach Rate (%)"].isna().all()
    assert garch["Minimum FZ0 Score"].isna().all()


def test_reproducibility():
    historical, forecasts = sample()

    first, _ = evaluate_sensitivity(
        historical, forecasts
    )

    second, _ = evaluate_sensitivity(
        historical, forecasts
    )

    pd.testing.assert_frame_equal(first, second)


def test_duplicate_configurations():
    historical, forecasts = sample()

    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_sensitivity(
            historical,
            forecasts,
            volatility_windows=(20, 20),
        )


def test_empty_configurations():
    historical, forecasts = sample()

    with pytest.raises(ValueError, match="No sensitivity"):
        evaluate_sensitivity(
            historical,
            forecasts,
            volatility_windows=(),
        )


def test_no_common_sample():
    historical, forecasts = sample()

    forecasts = forecasts[
        forecasts["Observation"] < 280
    ]

    with pytest.raises(ValueError, match="No common"):
        evaluate_sensitivity(historical, forecasts)
