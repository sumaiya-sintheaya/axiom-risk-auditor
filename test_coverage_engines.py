"""Deterministic, bounded tests for the small executable research scripts."""

from __future__ import annotations

import contextlib
import io
import runpy
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


class FixedGenerator:
    """Return compact deterministic arrays while recording requested sizes."""

    def __init__(self, values=(0.0, 1.0), sample_size=4):
        self.values = iter(values)
        self.sample_size = sample_size
        self.requests = []

    def _sample(self, size, values=None):
        self.requests.append(size)
        value = next(values if values is not None else self.values)
        shape = self._shape(size)
        if self.sample_size is None:
            return np.broadcast_to(np.asarray(value, dtype=float), shape)
        return np.full(shape, value, dtype=float)

    def _shape(self, size):
        if self.sample_size is None:
            return size
        if isinstance(size, tuple):
            return (self.sample_size, *size[1:])
        return self.sample_size

    def normal(self, loc, scale, size):
        self.requests.append(size)
        shape = self._shape(size)
        if self.sample_size is None:
            return np.broadcast_to(np.asarray(float(loc)), shape)
        return np.full(shape, float(loc), dtype=float)

    def standard_normal(self, size):
        return self._sample(size)

    def standard_t(self, df, size):
        self.requests.append(size)
        shape = self._shape(size)
        if self.sample_size is None:
            return np.broadcast_to(np.asarray(0.0), shape)
        return np.zeros(shape, dtype=float)

    def choice(self, values, size, replace=True):
        self.requests.append(size)
        return np.resize(np.asarray(values, dtype=float), self._shape(size))


def test_simulation_script_matches_constant_return_reference(
    monkeypatch, tmp_path, capsys
):
    import matplotlib.pyplot as plt

    generator = FixedGenerator(values=(0.001,), sample_size=None)
    monkeypatch.setattr(np.random, "default_rng", lambda seed=None: generator)
    monkeypatch.setattr(plt, "savefig", lambda *args, **kwargs: None)
    monkeypatch.chdir(tmp_path)

    namespace = runpy.run_path(str(Path(__file__).with_name("simulation.py")))

    expected = 10_000 * (1.0003**252)
    np.testing.assert_allclose(
        namespace["portfolio_values"][0, -1], expected, rtol=1e-12
    )
    assert namespace["portfolio_values"].shape == (5000, 252)
    assert np.isfinite(namespace["final_values"]).all()
    assert namespace["average_value"] == pytest.approx(expected)
    assert namespace["probability_of_loss"] == 0
    assert namespace["var_95"] == pytest.approx(10_000 - expected)
    assert namespace["expected_shortfall"] == pytest.approx(10_000 - expected)
    assert generator.requests == [(5000, 252)]
    assert "FINANCIAL RISK REPORT" in capsys.readouterr().out
    assert not (tmp_path / "risk_distribution.png").exists()


def test_portfolio_correlation_audit_uses_the_expected_allocation(
    monkeypatch, capsys
):
    import risk_metrics

    generator = FixedGenerator(values=(0.0, 1.0), sample_size=None)
    monkeypatch.setattr(np.random, "default_rng", lambda seed=None: generator)
    actual_calculate_risk = risk_metrics.calculate_risk
    audited_values = []

    def record_risk(initial_value, final_values, confidence=95):
        audited_values.append(np.asarray(final_values).copy())
        return actual_calculate_risk(initial_value, final_values, confidence)

    monkeypatch.setattr(risk_metrics, "calculate_risk", record_risk)
    runpy.run_path(str(Path(__file__).with_name("portfolio.py")))

    returns = [
        0.0003 + 0.005 * np.sqrt(1 - rho**2)
        for rho in (0.0, 0.5, 1.0)
    ]
    assert len(audited_values) == 3
    for values, daily_return in zip(audited_values, returns):
        np.testing.assert_allclose(values, 10_000 * (1 + daily_return) ** 252)
        assert np.isfinite(values).all()
    output = capsys.readouterr().out
    assert output.count("Correlation:") == 3
    assert "Correlation: 0.0" in output
    assert "Correlation: 0.5" in output
    assert "Correlation: 1.0" in output
    assert generator.requests == [(5000, 252)] * 2


def test_historical_audit_uses_synthetic_market_data_and_bootstrap(
    monkeypatch, capsys
):
    generator = FixedGenerator(values=(0.002,))
    monkeypatch.setattr(np.random, "default_rng", lambda seed=None: generator)
    market_data = types.ModuleType("market_data")
    market_data.returns = pd.DataFrame(
        {
            "SPY": [0.02, -0.01, 0.03, 0.00],
            "QQQ": [0.00, 0.01, -0.01, 0.02],
        }
    )
    monkeypatch.setitem(sys.modules, "market_data", market_data)

    namespace = runpy.run_path(str(Path(__file__).with_name("historical_audit.py")))

    expected_history = np.array([0.01, 0.0, 0.01, 0.01])
    np.testing.assert_allclose(namespace["historical_returns"], expected_history)
    expected_mean = expected_history.mean()
    np.testing.assert_allclose(namespace["normal_returns"], expected_mean)
    np.testing.assert_allclose(
        namespace["bootstrap_returns"],
        np.resize(expected_history, (4, 252)),
    )
    for values in namespace["models"].values():
        assert values.shape == (4, 252)
        assert np.isfinite(values).all()
    output = capsys.readouterr().out
    assert "Normal Monte Carlo" in output
    assert "Historical Bootstrap" in output
    assert generator.requests == [(5000, 252), (5000, 252)]


def test_main_entry_point_prints_version_and_ready_status(capsys):
    runpy.run_path(str(Path(__file__).with_name("main.py")))
    output = capsys.readouterr().out
    assert "AXIOM RISK AUDITOR" in output
    assert "Version 0.4.0" in output
    assert "System initialized successfully." in output


def test_pandas_reads_precision_sensitive_synthetic_csv_values():
    import io

    tokens = [
        "0.10000000000000002",
        "0.12345678901234566",
        "-0.99999999999999989",
        "1.0000000000000002",
    ]
    frame = pd.read_csv(io.StringIO("value\n" + "\n".join(tokens) + "\n"))
    expected = np.array([float(token) for token in tokens])
    np.testing.assert_array_equal(frame["value"].to_numpy(), expected)


def test_convergence_engine_builds_all_models_and_simulation_sizes(
    monkeypatch, capsys
):
    import garch_engine
    import garch_simulation

    generators = []

    def make_generator(seed=None):
        generator = FixedGenerator(values=(0.0, 0.001), sample_size=4)
        generator.seed = seed
        generators.append(generator)
        return generator

    monkeypatch.setattr(np.random, "default_rng", make_generator)
    fitted = {"fit": "synthetic"}
    monkeypatch.setattr(garch_engine, "fit_garch", lambda historical: fitted)
    garch_calls = []

    def simulate(parameters, shape, seed=None):
        garch_calls.append((parameters, shape, seed))
        return np.array([0.001, 0.002, -0.001, 0.0])

    monkeypatch.setattr(garch_simulation, "simulate_garch", simulate)
    module = runpy.run_path(str(Path(__file__).with_name("convergence_engine.py")))
    historical = np.array([-0.02, -0.01, 0.0, 0.01, 0.02, 0.03])
    result = module["run_convergence"](historical)

    expected_models = ["Normal", "Historical", "Student-t", "GARCH"]
    expected_sizes = [5000, 20000, 100000]
    assert list(result.columns) == [
        "Model",
        "Simulations",
        "Mean VaR ($)",
        "VaR SD ($)",
        "Mean ES ($)",
        "ES SD ($)",
    ]
    assert result[["Model", "Simulations"]].values.tolist() == [
        [model, size] for model in expected_models for size in expected_sizes
    ]
    assert np.isfinite(result.select_dtypes(include=[np.number])).all().all()
    assert np.allclose(result["VaR SD ($)"], 0, atol=1e-12)
    assert np.allclose(result["ES SD ($)"], 0, atol=1e-12)
    assert len(generators) == 120
    assert [
        generators[index].requests[0] for index in (0, 10, 20)
    ] == expected_sizes
    assert len(garch_calls) == 30
    assert garch_calls[0] == (fitted, (5000, 1), 0)
    assert garch_calls[-1] == (fitted, (100000, 1), 9)

    normal_5000 = result[
        (result["Model"] == "Normal") & (result["Simulations"] == 5000)
    ].iloc[0]
    mu = historical.mean()
    samples = np.full(4, mu)
    losses = 10_000 - 10_000 * (1 + samples)
    assert normal_5000["Mean VaR ($)"] == pytest.approx(
        np.percentile(losses, 99, method="linear")
    )
    assert normal_5000["Mean ES ($)"] == pytest.approx(losses.max())
    assert "Completed: GARCH | 100,000" in capsys.readouterr().out


def test_convergence_demo_expected_shortfall_and_runpy_are_bounded(
    monkeypatch, capsys
):
    generator = FixedGenerator(values=(0.0,), sample_size=100)
    monkeypatch.setattr(np.random, "default_rng", lambda seed=None: generator)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        namespace = runpy.run_path(str(Path(__file__).with_name("convergence_test.py")))

    expected = namespace["expected_shortfall"](np.linspace(-0.02, 0.02, 100))
    assert np.isfinite(expected)
    assert generator.requests
    assert all(request in [5000, 20000, 100000] for request in generator.requests)
    assert "Simulations: 100,000" in output.getvalue()
    assert capsys.readouterr().out == ""
