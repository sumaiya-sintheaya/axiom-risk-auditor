import runpy
import sys
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def simulation(tmp_path_factory):
    import os

    folder = tmp_path_factory.mktemp("simulation")
    previous = Path.cwd()

    try:
        os.chdir(folder)
        with patch.dict(os.environ, MPLBACKEND="Agg"):
            return runpy.run_path(str(ROOT / "simulation.py"))
    finally:
        os.chdir(previous)


def test_simulation_finite_values(simulation):
    assert np.isfinite(simulation["final_values"]).all()


def test_simulation_positive_investment(simulation):
    assert simulation["initial_investment"] > 0


def test_simulation_average(simulation):
    expected = np.mean(simulation["final_values"])
    assert simulation["average_value"] == pytest.approx(expected)


def test_simulation_loss_probability(simulation):
    values = simulation["final_values"]
    initial = simulation["initial_investment"]
    expected = 100 * np.mean(values < initial)
    assert simulation["probability_of_loss"] == pytest.approx(expected)


def test_simulation_var(simulation):
    values = simulation["final_values"]
    initial = simulation["initial_investment"]
    expected = initial - np.percentile(values, 5)
    assert simulation["var_95"] == pytest.approx(expected)


def test_simulation_expected_shortfall(simulation):
    values = simulation["final_values"]
    initial = simulation["initial_investment"]
    cutoff = np.percentile(values, 5)
    expected = initial - np.mean(values[values <= cutoff])
    assert simulation["expected_shortfall"] == pytest.approx(expected)


def test_simulation_tail_order(simulation):
    assert simulation["expected_shortfall"] >= simulation["var_95"]


@pytest.fixture(scope="module")
def portfolio():
    import risk_metrics

    with patch.object(
        risk_metrics,
        "calculate_risk",
        wraps=risk_metrics.calculate_risk
    ) as spy:
        env = runpy.run_path(str(ROOT / "portfolio.py"))
        calls = list(spy.call_args_list)

    return env, calls


def test_portfolio_scenario_count(portfolio):
    _, calls = portfolio
    assert len(calls) == 3


@pytest.mark.parametrize("index", [0, 1, 2])
def test_portfolio_dimensions(portfolio, index):
    _, calls = portfolio
    initial, values = calls[index].args
    assert initial == 10000
    assert values.shape == (5000,)
    assert np.isfinite(values).all()


@pytest.mark.parametrize("index,rho", [(0, 0.0), (1, 0.5), (2, 1.0)])
def test_portfolio_correlation_model(portfolio, index, rho):
    env, calls = portfolio
    a = env["shock_a"]
    b = env["shock_b"]

    combined = 0.5 * (
        (1 + rho) * a + np.sqrt(1 - rho**2) * b
    )

    daily = 0.0003 + 0.01 * combined
    expected = 10000 * np.prod(1 + daily, axis=1)

    np.testing.assert_allclose(
        calls[index].args[1], expected, rtol=1e-10
    )


def test_portfolio_diversification(portfolio):
    _, calls = portfolio
    spreads = [np.std(call.args[1]) for call in calls]
    assert spreads[0] < spreads[1] < spreads[2]


def test_portfolio_perfect_correlation(portfolio):
    env, _ = portfolio
    np.testing.assert_allclose(env["returns_a"], env["returns_b"])


@pytest.fixture(scope="module")
def historical():
    import risk_metrics

    data = pd.DataFrame({
        "A": [0.01, -0.02, 0.03, -0.01, 0.005],
        "B": [0.02, -0.01, 0.01, 0.00, -0.005],
    })

    market = types.ModuleType("market_data")
    market.returns = data

    with patch.dict(sys.modules, {"market_data": market}):
        with patch.object(
            risk_metrics,
            "calculate_risk",
            wraps=risk_metrics.calculate_risk
        ) as spy:
            env = runpy.run_path(str(ROOT / "historical_audit.py"))
            calls = list(spy.call_args_list)

    return env, calls, data


def test_historical_weights(historical):
    env, _, _ = historical
    np.testing.assert_allclose(env["weights"], [0.5, 0.5])


def test_historical_returns(historical):
    env, _, data = historical
    expected = data.mean(axis=1).to_numpy()
    np.testing.assert_allclose(env["historical_returns"], expected)


def test_historical_mean(historical):
    env, _, data = historical
    expected = data.mean(axis=1).mean()
    assert env["daily_mean"] == pytest.approx(expected)


def test_historical_sample_volatility(historical):
    env, _, data = historical
    expected = data.mean(axis=1).std(ddof=1)
    assert env["daily_volatility"] == pytest.approx(expected)


def test_historical_bootstrap_sampling(historical):
    env, _, _ = historical
    assert np.isin(
        env["bootstrap_returns"], env["historical_returns"]
    ).all()


@pytest.mark.parametrize("key", ["normal_returns", "bootstrap_returns"])
def test_historical_dimensions(historical, key):
    env, _, _ = historical
    assert env[key].shape == (5000, 252)
    assert np.isfinite(env[key]).all()


@pytest.mark.parametrize(
    "index,key",
    [(0, "normal_returns"), (1, "bootstrap_returns")]
)
def test_historical_compounding(historical, index, key):
    env, calls, _ = historical
    initial, actual = calls[index].args
    assert initial == 10000

    expected = initial * np.exp(
        np.log1p(env[key]).sum(axis=1)
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-10)


def test_historical_model_count(historical):
    _, calls, _ = historical
    assert len(calls) == 2
