"""CI-only AppTest in the real locked Streamlit/arch environment."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from public_data import demo_returns, replay_windows
from crisis_replay import replay_authorized_returns
from garch_engine import fit_garch
from garch_student_engine import fit_garch_student


def test_public_replay_uses_only_supplied_returns():
    returns = demo_returns()
    with patch("yfinance.download", side_effect=AssertionError("Network forbidden")) as download:
        result, paths, recovery = replay_authorized_returns(returns, replay_windows(returns, True))
        download.assert_not_called()
    assert len(result) == 3
    assert paths["Crisis"].str.startswith("Fictional stress").all()
    assert (result["Maximum Drawdown (%)"] <= 0).all()
    for label, start, stop in replay_windows(returns, True):
        expected = 10000 * np.prod(1 + returns.iloc[start:stop, :2].mean(axis=1))
        actual = result.loc[result["Crisis"] == label, "Final Value ($)"].iloc[0]
        np.testing.assert_allclose(actual, expected)
        assert paths.loc[paths["Crisis"] == label, "Portfolio Value ($)"].iloc[0] == 10000
    assert not recovery.empty


def test_nonconvergence_requires_explicit_opt_in():
    for function in (fit_garch, fit_garch_student):
        with patch(function.__module__ + ".arch_model") as make:
            fit = make.return_value.fit.return_value
            fit.convergence_flag = 1
            assert function([.001, -.002, .003], allow_nonconverged=True) is fit
            try:
                function([.001, -.002, .003])
            except RuntimeError:
                pass
            else:
                raise AssertionError("Strict private fit should reject nonconvergence")


def _frame_with(app, columns):
    for element in app.dataframe:
        value = element.value
        if isinstance(value, pd.DataFrame) and set(columns).issubset(value.columns):
            return value
    raise AssertionError(f"Missing dashboard table: {columns}")


def test_full_public_mode_launches_without_network_or_private_csvs(monkeypatch, tmp_path):
    monkeypatch.setenv("AXIOM_PUBLIC_MODE", "1")
    monkeypatch.delenv("AXIOM_ALLOW_LIVE_DATA", raising=False)
    monkeypatch.chdir(tmp_path)
    script = Path(__file__).resolve().with_name("dashboard.py")
    with patch("yfinance.download", side_effect=AssertionError("Unexpected public market download")) as download:
        app = AppTest.from_file(str(script), default_timeout=180).run()
        assert not app.exception
        assert not app.error
        assert any("Fictional" in str(item.value) or "fictional" in str(item.value) for item in app.warning)
        headings = [str(item.value) for item in app.subheader]
        for heading in (
            "Portfolio Risk Overview", "Comparative Risk Audit", "Advanced Statistical Validation",
            "Monte Carlo Convergence Diagnostics", "Custom Multi-Asset Portfolio Audit",
            "Model Uncertainty Quantification", "Stress Window Replay & Recovery",
            "Correlation Stress Test", "Export Quantitative Risk Audit",
        ):
            assert heading in headings, heading
        comparison = _frame_with(app, ["Model", "VaR ($)", "Expected Shortfall ($)"])
        assert len(comparison) == 5
        assert comparison["VaR ($)"].notna().all(), comparison
        assert comparison["Expected Shortfall ($)"].notna().all(), comparison
        # Model update and data-source guard are real Streamlit reruns.
        model = next(item for item in app.sidebar.selectbox if item.label == "Probability model")
        model.set_value("GARCH Student-t").run()
        assert not app.exception
        assert not app.error
        # Run a real convergence calculation plus stress and recovery visuals.
        button = next(item for item in app.button if item.label == "Run Monte Carlo convergence diagnostics")
        button.click().run()
        assert not app.exception
        convergence = _frame_with(app, ["Model", "Simulations", "VaR SD ($)", "ES SD ($)"])
        assert len(convergence) == 12
        button = next(item for item in app.button if item.label == "Run model uncertainty quantification")
        button.click().run()
        assert not app.exception
        uncertainty = _frame_with(app, ["Model", "Lower Bound ($)", "Upper Bound ($)"])
        assert len(uncertainty) == 3
        assert (uncertainty["Upper Bound ($)"] >= uncertainty["Lower Bound ($)"]).all()
        button = next(item for item in app.button if item.label == "Run Multi-Asset Risk Audit")
        button.click().run()
        assert not app.exception
        assert not app.error
        allocation = _frame_with(app, ["Asset", "Weight (%)"])
        assert len(allocation) == 4
        assert np.isclose(allocation["Weight (%)"].sum(), 100)
        # Changing to the upload source without an authorized file must not trigger a market request.
        app.sidebar.radio[0].set_value("Upload authorized daily returns CSV").run()
        assert not app.exception
        assert any("Confirm authorization" in str(item.value) for item in app.info)
        download.assert_not_called()
    assert not (tmp_path / "exports_private").exists()
    assert not (tmp_path / "data_private").exists()
