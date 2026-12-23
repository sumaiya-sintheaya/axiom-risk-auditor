import sys
from types import SimpleNamespace
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from risk_metrics import calculate_risk, empirical_expected_shortfall
from backtest import kupiec_test as basic_kupiec, run_basic_backtest
from advanced_backtest import kupiec_test, christoffersen_test, run_backtest


@pytest.mark.parametrize(
    "losses,confidence,expected",
    [
        ([1, 2, 3, 4, 5, 6, 7], 75, 11.5 / 1.75),
        (list(range(1, 101)), 95, 98),
        ([1, 2, 3], 99, 3),
        ([0, 0, 10, 10], 62.5, 10),
        ([-3, -2, -1], 95, -1),
    ],
)
def test_expected_shortfall(losses, confidence, expected):
    assert empirical_expected_shortfall(losses, confidence) == pytest.approx(expected)


@pytest.mark.parametrize(
    "losses,confidence",
    [([], 95), ([1, np.nan], 95), ([[1, 2]], 95), ([1, 2], 100), ([1, 2], 0)],
)
def test_invalid_risk_input(losses, confidence):
    with pytest.raises(ValueError):
        empirical_expected_shortfall(losses, confidence)


def test_risk_interface():
    result = calculate_risk(100, [80, 90, 100, 110, 120])
    assert result["average_value"] == 100
    assert result["probability_of_loss"] == 40
    assert result["value_at_risk"] == pytest.approx(18)
    assert result["expected_shortfall"] == 20


@pytest.mark.parametrize("breaches", [0, 5, 20, 100])
def test_kupiec_agreement(breaches):
    hits = [1] * breaches + [0] * (100 - breaches)
    assert kupiec_test(hits, 0.05) == pytest.approx(basic_kupiec(breaches, 100, 0.05))
    if breaches == 5:
        assert kupiec_test(hits, 0.05) == pytest.approx(1)


def test_zero_breaches_known_likelihood():
    assert kupiec_test([0] * 100, 0.05) == pytest.approx(
        chi2.sf(-200 * np.log(0.95), 1)
    )


@pytest.mark.parametrize("hits", [[], [0, 2, 1], [0, np.nan], [[0, 1]]])
def test_invalid_hits(hits):
    with pytest.raises(ValueError):
        kupiec_test(hits, 0.05)


def test_christoffersen_independence():
    # Transitions 00,01,11,10 each appear once; both conditional rates = 0.5.
    p_ind, p_cc = christoffersen_test([0, 0, 1, 1, 0], 0.5)
    assert p_ind == pytest.approx(1)
    assert p_cc == pytest.approx(1)


def test_christoffersen_clustering():
    # Four 00, one 01, four 11; row-specific fitted rates are .2 and 1.
    hits = [0] * 5 + [1] * 5
    p_ind, p_cc = christoffersen_test(hits, 0.5)
    markov = 4 * np.log(0.8) + np.log(0.2)
    independent = 4 * np.log(4 / 9) + 5 * np.log(5 / 9)
    target = 9 * np.log(0.5)
    assert p_ind == pytest.approx(chi2.sf(2 * (markov - independent), 1))
    assert p_cc == pytest.approx(chi2.sf(2 * (markov - target), 2))


@pytest.mark.parametrize("hits", [[0] * 10, [1] * 10, [0]])
def test_christoffersen_degenerate(hits):
    assert all(np.isnan(x) for x in christoffersen_test(hits, 0.05))


def test_basic_known_breach():
    summary = run_basic_backtest([0.0, 0.0, -0.2], window=2)
    assert len(summary) == 4
    assert (summary["Breaches"] == 1).all()
    assert (summary["Observations"] == 1).all()


@pytest.mark.parametrize(
    "history,window", [([0, 0.1], 2), ([0, np.nan, 0.1], 2), ([0, 0.1, 0.2], 1)]
)
def test_bad_history(history, window):
    with pytest.raises(ValueError):
        run_basic_backtest(history, window)


def _install_fake_garch(monkeypatch, calls, convergence_flag=0):
    def fit(past):
        calls.append(np.array(past))

        def forecast(horizon, reindex):
            assert horizon == 1 and reindex is False
            return SimpleNamespace(variance=pd.DataFrame([[4.0]]))

        return SimpleNamespace(
            params={"mu": 0.0, "nu": 5.0},
            forecast=forecast,
            convergence_flag=convergence_flag,
        )

    monkeypatch.setitem(sys.modules, "garch_engine", SimpleNamespace(fit_garch=fit))
    monkeypatch.setitem(
        sys.modules, "garch_student_engine", SimpleNamespace(fit_garch_student=fit)
    )


def test_rolling_forecasts_and_no_lookahead(monkeypatch):
    calls = []
    _install_fake_garch(monkeypatch, calls)
    series = pd.Series(
        [0.01, -0.02, 0.03, -0.04, 0.05], index=pd.date_range("2020-01-01", periods=5)
    )
    summary, forecasts = run_backtest(series, window=3, return_forecasts=True)
    assert len(summary) == 10
    assert len(forecasts) == 20
    assert len(calls) == 4
    for i in range(2):
        for actual in calls[2 * i : 2 * i + 2]:
            np.testing.assert_array_equal(actual, series.iloc[i : i + 3])
    assert (forecasts["Training End"] < forecasts["Date"]).all()
    first = forecasts[
        (forecasts["Observation"] == 3)
        & (forecasts["Model"] == "Normal")
        & (forecasts["Confidence"] == 95)
    ].iloc[0]
    past = series.iloc[:3]
    assert first["VaR (return)"] == pytest.approx(
        NormalDist().inv_cdf(0.95) * past.std() - past.mean()
    )
    assert first["Actual Loss (return)"] == pytest.approx(0.04)
    assert (
        forecasts["Breach"]
        == (forecasts["Actual Loss (return)"] > forecasts["VaR (return)"]).astype(int)
    ).all()
    assert (summary["Observations"] == 2).all()
    assert isinstance(run_backtest(series, window=3), pd.DataFrame)


def test_nonconvergence_flag(monkeypatch):
    _install_fake_garch(monkeypatch, [], 1)
    summary, forecasts = run_backtest(
        [0.0, 0.01, -0.02, 0.03], window=2, return_forecasts=True
    )
    garch = summary[summary["Model"].str.startswith("GARCH")]
    assert (garch["Nonconverged Forecasts"] == 2).all()
    assert (garch["Verdict"] == "UNRELIABLE FIT").all()
    assert (garch["Independence Verdict"] == "UNRELIABLE FIT").all()
    assert (garch["Conditional Coverage Verdict"] == "UNRELIABLE FIT").all()
    assert (
        forecasts.loc[forecasts["Model"] == "GARCH", "GARCH Convergence Flag"] == 1
    ).all()


def test_rolling_es_forecast_values(monkeypatch):
    from tail_forecasts import (
        normal_expected_shortfall,
        student_t_expected_shortfall,
    )

    _install_fake_garch(monkeypatch, [])

    history = np.array([0.01, -0.02, 0.03, -0.04, 0.05])

    summary, forecasts = run_backtest(history, window=3, return_forecasts=True)

    past = history[:3]
    mu = past.mean()
    sigma = past.std(ddof=1)

    for level in [95, 99]:
        expected = {
            "Normal": normal_expected_shortfall(mu, sigma, level),
            "Historical": 0.02,
            "Student-t": student_t_expected_shortfall(mu, sigma, 5, level),
            "GARCH": normal_expected_shortfall(0, 0.02, level),
            "GARCH Student-t": student_t_expected_shortfall(0, 0.02, 5, level),
        }

        for model, value in expected.items():
            row = forecasts[
                (forecasts["Observation"] == 3)
                & (forecasts["Model"] == model)
                & (forecasts["Confidence"] == level)
            ].iloc[0]

            assert row["ES (return)"] == pytest.approx(value)


def test_es_calibration_summary(monkeypatch):
    _install_fake_garch(monkeypatch, [])

    summary, forecasts = run_backtest(
        [0.01, -0.02, 0.03, -0.04, 0.05],
        window=3,
        return_forecasts=True,
    )

    alpha = (100 - forecasts["Confidence"]) / 100

    expected = (
        forecasts["VaR (return)"]
        + np.maximum(
            forecasts["Actual Loss (return)"] - forecasts["VaR (return)"],
            0,
        )
        / alpha
        - forecasts["ES (return)"]
    )

    np.testing.assert_allclose(
        forecasts["ES Calibration Residual (return)"],
        expected,
    )

    for _, row in summary.iterrows():
        group = forecasts[
            (forecasts["Model"] == row["Model"])
            & (forecasts["Confidence"] == row["Confidence"])
        ]

        assert row["Mean ES (return)"] == pytest.approx(group["ES (return)"].mean())

        assert row["Mean ES Calibration Residual (return)"] == pytest.approx(
            group["ES Calibration Residual (return)"].mean()
        )


def test_es_no_lookahead(monkeypatch):
    _install_fake_garch(monkeypatch, [])

    _, first = run_backtest(
        [0.01, -0.02, 0.03, -0.04, 0.05],
        window=3,
        return_forecasts=True,
    )

    _, second = run_backtest(
        [0.01, -0.02, 0.03, -0.30, 0.05],
        window=3,
        return_forecasts=True,
    )

    columns = ["VaR (return)", "ES (return)"]

    np.testing.assert_allclose(
        first.loc[first["Observation"] == 3, columns],
        second.loc[second["Observation"] == 3, columns],
    )


def test_es_nonconvergence_status(monkeypatch):
    _install_fake_garch(monkeypatch, [], 1)

    summary = run_backtest(
        [0.01, -0.02, 0.03, -0.04],
        window=2,
    )

    garch = summary["Model"].str.startswith("GARCH")

    assert (summary.loc[garch, "ES Diagnostic Status"] == "UNRELIABLE FIT").all()

    assert (summary.loc[~garch, "ES Diagnostic Status"] == "DESCRIPTIVE ONLY").all()


def test_hac_summary_matches_forecasts(monkeypatch):
    from es_calibration import es_calibration_test

    _install_fake_garch(monkeypatch, [])

    rng = np.random.default_rng(42)
    history = rng.normal(0, 0.01, 240)

    summary, forecasts = run_backtest(history, window=20, return_forecasts=True)

    for _, row in summary.iterrows():
        subset = forecasts[
            (forecasts["Model"] == row["Model"])
            & (forecasts["Confidence"] == row["Confidence"])
        ]

        expected = es_calibration_test(
            subset["ES Calibration Residual (return)"],
            confidence=row["Confidence"],
        )

        assert row["ES HAC Verdict"] == expected["ES HAC Verdict"]

        if np.isnan(expected["ES HAC P-value"]):
            assert np.isnan(row["ES HAC P-value"])
        else:
            assert row["ES HAC P-value"] == pytest.approx(expected["ES HAC P-value"])


def test_hac_unreliable_status(monkeypatch):
    _install_fake_garch(monkeypatch, [], 1)

    summary = run_backtest(
        [0.01, -0.02, 0.03, -0.04],
        window=2,
    )

    garch = summary["Model"].str.startswith("GARCH")

    assert (summary.loc[garch, "ES HAC Verdict"] == "UNRELIABLE FIT").all()

    assert summary.loc[garch, "ES HAC P-value"].isna().all()
