"""Offline UI coverage using synthetic returns and headless Streamlit doubles."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest


def synthetic_returns(rows=300):
    index = pd.date_range("2021-01-01", periods=rows, freq="B")
    phase = np.arange(rows, dtype=float)
    return pd.DataFrame(
        {
            "SPY": 0.0002 + 0.008 * np.sin(phase * 0.71),
            "QQQ": 0.0004 + 0.011 * np.cos(phase * 0.43),
        },
        index=index,
    )


class Element:
    def __init__(self, ui, kind):
        self.ui = ui
        self.kind = kind

    def metric(self, label, value, *args, **kwargs):
        self.ui.record("metric", label, value)

    def selectbox(self, label, options, index=0, key=None, **kwargs):
        self.ui.record("selectbox", label, list(options), key)
        value = self.ui.values.get(key, self.ui.values.get(label))
        if value in options:
            return value
        return list(options)[index]


class Layout:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class HeadlessStreamlit:
    def __init__(self, values=None, submitted=False):
        self.values = values or {}
        self.submitted = submitted
        self.events = []
        self.session_state = {}
        self.sidebar = Element(self, "sidebar")

    def record(self, kind, *args):
        self.events.append((kind, *args))

    def __getattr__(self, name):
        if name in {
            "title", "subheader", "caption", "markdown", "info", "warning",
            "error", "metric", "dataframe", "line_chart", "bar_chart",
            "write", "divider", "altair_chart",
        }:
            return lambda *args, **kwargs: self.record(name, *args)
        raise AttributeError(name)

    def columns(self, count, **_kwargs):
        return [Element(self, f"column-{i}") for i in range(count)]

    def tabs(self, labels):
        self.record("tabs", list(labels))
        return [Layout() for _ in labels]

    def selectbox(self, label, options, index=0, key=None, **kwargs):
        return Element(self, "root").selectbox(
            label, options, index=index, key=key, **kwargs
        )

    def form(self, _key):
        return Layout()

    def form_submit_button(self, label):
        self.record("form_submit_button", label)
        return self.submitted

    def text_input(self, label, value=""):
        return self.values.get(label, value)

    def number_input(self, label, **kwargs):
        return self.values.get(label, kwargs.get("value"))

    def spinner(self, _message):
        return Layout()


def _forecast_data():
    rows = []
    losses = np.tile([0.01, 0.03, -0.01, 0.02, 0.04, 0.005], 4)
    for confidence in (95, 99):
        for model, var in (("Normal", 0.02), ("GARCH", 0.025)):
            for observation, loss in enumerate(losses):
                rows.append(
                    {
                        "Observation": observation,
                        "Model": model,
                        "Confidence": confidence,
                        "Actual Loss (return)": loss,
                        "VaR (return)": var,
                        "ES (return)": 0.04,
                        "GARCH Convergence Flag": 0 if model == "GARCH" else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def test_dashboard_app_renders_synthetic_outputs_controls_and_html_report(
    monkeypatch, tmp_path
):
    import garch_engine
    import garch_simulation
    import garch_student_engine
    import streamlit

    synthetic = synthetic_returns()
    market_data = types.ModuleType("market_data")
    market_data.returns = synthetic
    monkeypatch.setitem(sys.modules, "market_data", market_data)

    monkeypatch.setattr(garch_engine, "fit_garch", lambda historical: {"mu": 0.0})
    monkeypatch.setattr(
        garch_simulation,
        "simulate_garch",
        lambda fitted, shape, seed=None: np.full(shape, 0.0001),
    )
    monkeypatch.setattr(
        garch_student_engine,
        "fit_garch_student",
        lambda historical: {"mu": 0.0},
    )
    monkeypatch.setattr(
        garch_student_engine,
        "simulate_garch_student",
        lambda fitted, shape, seed=None: np.full(shape, 0.0001),
    )

    convergence = pd.DataFrame(
        [
            {
                "Model": model,
                "Simulations": size,
                "VaR SD ($)": 12.0 / size**0.5,
                "ES SD ($)": 20.0 / size**0.5,
            }
            for model in ("Normal", "Historical", "Student-t", "GARCH")
            for size in (5000, 20000, 100000)
        ]
    )
    uncertainty = pd.DataFrame(
        [
            {
                "Confidence": confidence,
                "Metric": metric,
                "Model": "Normal",
                "Estimate ($)": 200.0,
                "Lower Bound ($)": 150.0,
                "Upper Bound ($)": 250.0,
            }
            for confidence in (95, 99)
            for metric in ("VaR", "ES")
        ]
    )
    crisis_results = pd.DataFrame(
        [
            {
                "Crisis": "Synthetic downturn",
                "Final Value ($)": 9400.0,
                "Maximum Drawdown (%)": -12.0,
                "Recovery Status": "Not recovered",
            }
        ]
    )
    crisis_paths = pd.DataFrame(
        {
            "Date": pd.date_range("2020-01-01", periods=3),
            "Crisis": ["Synthetic downturn"] * 3,
            "Portfolio Value ($)": [10000.0, 9000.0, 9400.0],
            "Drawdown (%)": [0.0, -10.0, -6.0],
        }
    )
    original_read_csv = pd.read_csv

    def synthetic_csv(path, *args, **kwargs):
        name = str(path)
        if name.endswith("advanced_backtest_results.csv"):
            return pd.DataFrame(
                [
                    {
                        "Model": "Normal",
                        "Confidence": confidence,
                        "Observations": 48,
                        "Breaches": 2,
                        "Expected (%)": 5.0,
                        "Observed (%)": 4.17,
                        "P-value": 0.8,
                        "Verdict": "NOT REJECTED",
                    }
                    for confidence in (95, 99)
                ]
            )
        if name.endswith("advanced_backtest_forecasts.csv"):
            raise FileNotFoundError(name)
        if name.endswith("convergence_results.csv"):
            return convergence.copy()
        if name.endswith("uncertainty_results.csv"):
            return uncertainty.copy()
        if name.endswith("crisis_replay_results.csv"):
            return crisis_results.copy()
        if name.endswith("crisis_replay_paths.csv"):
            return crisis_paths.copy()
        return original_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", synthetic_csv)
    captured_downloads = []
    original_download = streamlit.download_button

    def capture_download(label, data=None, **kwargs):
        captured_downloads.append((label, data, kwargs))
        return original_download(label, data=data, **kwargs)

    monkeypatch.setattr(streamlit, "download_button", capture_download)
    streamlit.cache_data.clear()
    monkeypatch.chdir(tmp_path)

    script = Path(__file__).with_name("dashboard.py")
    app = AppTest.from_file(str(script), default_timeout=90).run()

    assert not app.exception
    assert any("Portfolio Risk Overview" in item.value for item in app.subheader)
    assert any("Average final value" in item.label for item in app.metric)
    assert any("Correlation Stress Test" in item.value for item in app.subheader)
    assert len(captured_downloads) == 1
    label, report_bytes, _ = captured_downloads[0]
    report = report_bytes.decode("utf-8")
    assert label == "Download Quantitative Risk Audit"
    assert "Quantitative Risk Audit" in report
    assert "Portfolio Configuration" in report
    assert "Comparative Model Audit" in report
    assert "Synthetic downturn" not in report

    app.sidebar.number_input[0].set_value(25000)
    app.sidebar.slider[0].set_value(0)
    app.run()
    assert not app.exception
    assert any(
        "QQQ allocation: 100%" in item.value for item in app.sidebar.markdown
    )
    assert "Initial capital: $25,000.00" in captured_downloads[-1][1].decode("utf-8")
    assert "SPY allocation: 0%" in captured_downloads[-1][1].decode("utf-8")
    assert "QQQ allocation: 100%" in captured_downloads[-1][1].decode("utf-8")


def test_dashboard_reports_market_data_failure_offline(monkeypatch, tmp_path):
    import streamlit

    monkeypatch.setitem(sys.modules, "market_data", types.ModuleType("market_data"))
    streamlit.cache_data.clear()
    monkeypatch.chdir(tmp_path)

    script = Path(__file__).with_name("dashboard.py")
    app = AppTest.from_file(str(script), default_timeout=30).run()

    assert any("Market data unavailable:" in item.value for item in app.error)
    assert not app.exception


def test_multi_asset_dashboard_validates_and_renders_synthetic_allocation(
    monkeypatch,
):
    import multi_asset_dashboard as dashboard

    ui = HeadlessStreamlit(
        {
            "Asset tickers": "spy, qqq",
            "Portfolio weights (%)": "60, 40",
        },
        submitted=True,
    )
    returns = pd.DataFrame(
        {"SPY": [0.01, -0.01, 0.02], "QQQ": [0.02, 0.00, -0.01]}
    )
    observed = {}

    def load_assets(tickers):
        observed["tickers"] = tickers
        return returns[tickers]

    monkeypatch.setattr(dashboard, "load_asset_returns", load_assets)
    monkeypatch.setattr(
        dashboard,
        "construct_portfolio",
        lambda frame, weights: frame.to_numpy() @ weights,
    )
    monkeypatch.setattr(dashboard, "st", ui)

    def generate_returns(_model, _historical, shape):
        return np.broadcast_to(np.array([0.001]), shape)

    dashboard.render_multi_asset(generate_returns)

    assert observed["tickers"] == ["SPY", "QQQ"]
    result = ui.session_state["multi_asset_results"]
    pd.testing.assert_frame_equal(
        result["allocation"],
        pd.DataFrame({"Asset": ["SPY", "QQQ"], "Weight (%)": [60.0, 40.0]}),
    )
    assert len(result["comparison"]) == 5
    assert np.isfinite(result["comparison"]["VaR ($)"]).all()
    assert any(
        event[0] == "subheader" and event[1] == "Multi-Asset Model Comparison"
        for event in ui.events
    )


@pytest.mark.parametrize(
    ("tickers", "weights", "message"),
    [
        ("SPY, QQQ", "70, 20", "must total 100%"),
        ("SPY, QQQ", "60", "Each asset requires one weight."),
        ("SPY, QQQ", "110, -10", "Negative weights not supported."),
        ("SPY, QQQ", "nan, 100", "Invalid weights."),
    ],
)
def test_multi_asset_dashboard_shows_input_errors(
    monkeypatch, tickers, weights, message
):
    import multi_asset_dashboard as dashboard

    ui = HeadlessStreamlit(
        {"Asset tickers": tickers, "Portfolio weights (%)": weights},
        submitted=True,
    )
    monkeypatch.setattr(dashboard, "st", ui)
    dashboard.render_multi_asset(lambda *_args: pytest.fail("invalid portfolio ran"))

    assert any(event[0] == "error" and message in event[1] for event in ui.events)


def test_backtest_and_supporting_dashboards_render_and_handle_missing_data(
    monkeypatch,
):
    import backtest_dashboard
    import forecast_performance_dashboard
    import regime_dashboard
    import sensitivity_dashboard

    summary = pd.DataFrame(
        {
            "Model": ["Normal"],
            "Confidence": [95],
            "Observations": [10],
            "Breaches": [1],
            "Expected (%)": [5.0],
            "Observed (%)": [10.0],
            "P-value": [0.5],
            "Verdict": ["NOT REJECTED"],
        }
    )
    no_data_ui = HeadlessStreamlit()
    monkeypatch.setattr(backtest_dashboard, "st", no_data_ui)
    monkeypatch.setattr(forecast_performance_dashboard, "st", no_data_ui)
    monkeypatch.setattr(regime_dashboard, "st", no_data_ui)
    monkeypatch.setattr(sensitivity_dashboard, "st", no_data_ui)
    backtest_dashboard.render_backtest_validation(summary, forecasts=None)
    regime_dashboard.render_market_regimes(None)
    sensitivity_dashboard.render_sensitivity(pd.DataFrame())
    assert any(event[0] == "dataframe" for event in no_data_ui.events)
    assert sum(event[0] == "info" for event in no_data_ui.events) >= 3

    forecasts = _forecast_data()
    performance_ui = HeadlessStreamlit()
    monkeypatch.setattr(forecast_performance_dashboard, "st", performance_ui)
    forecast_performance_dashboard.render_forecast_performance(forecasts)
    assert any(
        event[0] == "markdown"
        and "Out-of-sample forecast performance" in event[1]
        for event in performance_ui.events
    )
    displayed = [
        event[1]
        for event in performance_ui.events
        if event[0] == "dataframe"
    ]
    assert len(displayed) == 2
    assert "Mean Quantile Score" in displayed[0].columns
    assert "Holm P-value" in displayed[1].columns


def test_backtest_dashboard_renders_forecast_summary_and_history(
    monkeypatch, tmp_path
):
    import backtest_dashboard
    import forecast_performance_dashboard
    import regime_dashboard
    import sensitivity_dashboard

    ui = HeadlessStreamlit()
    for module in (
        backtest_dashboard,
        forecast_performance_dashboard,
        regime_dashboard,
        sensitivity_dashboard,
    ):
        monkeypatch.setattr(module, "st", ui)
    monkeypatch.chdir(tmp_path)

    summary = pd.DataFrame(
        [
            {
                "Model": "Normal",
                "Confidence": 95,
                "Observations": 24,
                "Breaches": 2,
                "Expected (%)": 5.0,
                "Observed (%)": 8.33,
                "P-value": 0.5,
                "Verdict": "NOT REJECTED",
                "Mean ES (return)": 0.04,
                "Mean ES Calibration Residual (return)": 0.0,
                "ES HAC Std Error (return)": 0.01,
                "ES HAC P-value": 0.5,
                "ES HAC CI Lower (return)": 0.02,
                "ES HAC CI Upper (return)": 0.06,
                "ES HAC Verdict": "NOT REJECTED",
                "ES HAC Note": "Synthetic sample",
            }
        ]
    )
    backtest_dashboard.render_backtest_validation(summary, _forecast_data())

    tab_labels = next(
        event[1] for event in ui.events if event[0] == "tabs"
    )
    assert tab_labels == [
        "VaR coverage",
        "ES calibration",
        "Forecast history",
        "Forecast performance",
        "Market regimes",
        "Sensitivity & robustness",
    ]
    dataframes = [
        event[1] for event in ui.events if event[0] == "dataframe"
    ]
    assert len(dataframes) == 4
    assert "ES HAC Verdict" in dataframes[1].columns
    assert "VaR Rank" in dataframes[2].columns
    assert any(
        event[0] == "line_chart" for event in ui.events
    )
    assert any(
        event[0] == "markdown"
        and "Pairwise predictive accuracy" in event[1]
        for event in ui.events
    )


def test_supporting_dashboard_modules_report_unavailable_snapshot(
    monkeypatch, tmp_path
):
    import regime_dashboard
    import sensitivity_dashboard

    monkeypatch.chdir(tmp_path)
    ui = HeadlessStreamlit()
    monkeypatch.setattr(regime_dashboard, "st", ui)
    monkeypatch.setattr(sensitivity_dashboard, "st", ui)
    forecasts = _forecast_data()

    regime_dashboard.render_market_regimes(forecasts)
    sensitivity_dashboard.render_sensitivity(forecasts)

    messages = [event[1] for event in ui.events if event[0] == "info"]
    assert any(
        "Regime analysis requires aligned historical returns" in message
        for message in messages
    )
    assert any(
        message == "Historical benchmark snapshot unavailable."
        for message in messages
    )


def test_regime_and_sensitivity_dashboards_render_synthetic_results(
    monkeypatch, tmp_path
):
    import regime_dashboard
    import sensitivity_dashboard

    history = synthetic_returns(rows=12)
    synthetic_path = "historical_returns.csv"

    def synthetic_csv(path, *args, **kwargs):
        assert str(path).endswith(synthetic_path)
        return history.copy()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        regime_dashboard.Path,
        "exists",
        lambda self: str(self).endswith(synthetic_path),
    )
    monkeypatch.setattr(
        sensitivity_dashboard.Path,
        "exists",
        lambda self: str(self).endswith(synthetic_path),
    )
    monkeypatch.setattr(pd, "read_csv", synthetic_csv)

    regime_summary = pd.DataFrame(
        [
            {"Confidence": 95, "Regime": regime, "Breaches": 1}
            for regime in ("Low", "Normal", "High")
        ]
    )
    scored = pd.DataFrame(
        {
            "Observation": range(12),
            "Regime": ["Low", "Normal", "High"] * 4,
        }
    )
    regimes = pd.DataFrame(
        {
            "Observation": range(12),
            "Annualized Volatility": np.linspace(0.1, 0.3, 12),
            "Lower Threshold": np.full(12, 0.12),
            "Upper Threshold": np.full(12, 0.24),
        }
    )
    diagnostics = pd.DataFrame({"Test": ["Squared returns"], "P-value": [0.01]})
    correlations = pd.DataFrame(
        {
            "Lag": [1, 2, 1, 2],
            "Series": ["Returns", "Returns", "Squared returns", "Squared returns"],
            "Autocorrelation": [0.1, 0.05, 0.3, 0.2],
        }
    )
    monkeypatch.setattr(
        regime_dashboard,
        "load_regime_results",
        lambda _historical, _forecasts: (
            regime_summary,
            scored,
            regimes,
            diagnostics,
            correlations,
        ),
    )
    regime_ui = HeadlessStreamlit()
    monkeypatch.setattr(regime_dashboard, "st", regime_ui)
    regime_dashboard.render_market_regimes(_forecast_data())

    regime_metrics = [
        event[1] for event in regime_ui.events if event[0] == "metric"
    ]
    assert regime_metrics == ["Low volatility", "Normal volatility", "High volatility"]
    assert any(
        event[0] == "markdown"
        and "Historical Market Regime Analysis" in event[1]
        for event in regime_ui.events
    )
    assert len([event for event in regime_ui.events if event[0] == "line_chart"]) == 2
    assert len([event for event in regime_ui.events if event[0] == "dataframe"]) == 2

    configurations = [
        (volatility_window, calibration_window)
        for volatility_window in (10, 20, 40)
        for calibration_window in (63, 126, 252)
    ]
    sensitivity_results = pd.DataFrame(
        [
            {
                "Confidence": 95,
                "Regime": "High",
                "Model": "Normal",
                "Volatility Window": vol_window,
                "Calibration Window": cal_window,
                "Common Sample Size": 8,
                "Observations": 8,
                "Observed (%)": 12.5,
                "Coverage Gap (pp)": 7.5,
                "Mean Quantile Score": 0.01,
                "Mean FZ0 Score": 0.02,
                "Fit Status": "OK",
                "FZ0 Status": "OK",
                "Sample Warning": "",
            }
            for vol_window, cal_window in configurations
        ]
    )
    assignments = pd.DataFrame(
        {"Observation": range(12), "Regime": ["High"] * 12}
    )
    robustness = pd.DataFrame(
        [
            {
                "Confidence": 95,
                "Regime": "High",
                "Model": "Normal",
                "Reliable Configurations": 9,
                "Minimum Observations": 8,
                "Maximum Observations": 8,
                "Minimum Breach Rate (%)": 0.0,
                "Maximum Breach Rate (%)": 25.0,
                "Mean Absolute Coverage Gap (pp)": 7.5,
            }
        ]
    )
    stability = pd.DataFrame(
        [
            {
                "Confidence": 95,
                "Regime": "High",
                "Score Type": "Quantile",
                "Model": "Normal",
                "Complete Comparisons": 9,
                "Mean Rank": 1.0,
                "Best Rank": 1,
                "Worst Rank": 1,
                "First Place Share (%)": 100.0,
            }
        ]
    )
    monkeypatch.setattr(
        sensitivity_dashboard,
        "load_sensitivity_results",
        lambda _historical, _forecasts: (
            sensitivity_results,
            assignments,
            robustness,
            stability,
        ),
    )
    sensitivity_ui = HeadlessStreamlit()
    monkeypatch.setattr(sensitivity_dashboard, "st", sensitivity_ui)
    sensitivity_dashboard.render_sensitivity(_forecast_data())

    sensitivity_metrics = [
        (event[1], event[2])
        for event in sensitivity_ui.events
        if event[0] == "metric"
    ]
    assert sensitivity_metrics == [
        ("Configurations", 9),
        ("Common observations", 8),
        ("Regime assignments", "12"),
    ]
    assert len(
        [event for event in sensitivity_ui.events if event[0] == "dataframe"]
    ) == 3
    assert len(
        [event for event in sensitivity_ui.events if event[0] == "bar_chart"]
    ) == 1
