import pandas as pd
import numpy as np
import pytest
from crisis_replay import (
    calculate_recovery_episodes, calculate_recovery_followup,
    calculate_time_underwater, build_recovery_path, run_crisis_replay,
)


def test_complete_recovery():
    episodes = calculate_recovery_episodes(pd.Series([0, -20, -40, -10, 0]))
    assert len(episodes) == 1
    assert episodes[0]["Peak-to-Recovery"] == 4
    assert episodes[0]["Trough-to-Recovery"] == 2
    assert episodes[0]["Status"] == "Recovered"


def test_ongoing_drawdown():
    episodes = calculate_recovery_episodes(pd.Series([0, -10, -20]))
    assert episodes[0]["Recovery"] is None
    assert episodes[0]["Peak-to-Recovery"] is None
    assert episodes[0]["Status"] == "Ongoing"


def test_flat_portfolio():
    assert calculate_recovery_episodes(pd.Series([0, 0, 0, 0])) == []


def test_multiple_episodes():
    episodes = calculate_recovery_episodes(pd.Series([0, -10, 0, -30, 0]))
    assert len(episodes) == 2
    assert episodes[1]["Trough"] == 3


def test_repeated_peaks():
    episodes = calculate_recovery_episodes(pd.Series([0, 0, -20, 0]))
    assert episodes[0]["Peak"] == 1
    assert episodes[0]["Peak-to-Recovery"] == 2


def test_recovery_after_crisis():
    values = pd.Series([100., 80., 50.])
    episode = {"Peak": 0, "Trough": 2, "Recovery": None}
    future = pd.Series([.5, .5], index=[3, 4])
    result = calculate_recovery_followup(episode, values, future)
    assert result["Follow-up Recovery Date"] == 4
    assert result["Follow-up Peak-to-Recovery"] == 4
    assert result["Follow-up Crisis Trough-to-Recovery"] == 2
    assert result["Follow-up Status"] == "Recovered after crisis"


def test_followup_ongoing():
    values = pd.Series([100., 80., 50.])
    episode = {"Peak": 0, "Trough": 2, "Recovery": None}
    future = pd.Series([.1, .1], index=[3, 4])
    result = calculate_recovery_followup(episode, values, future)
    assert result["Follow-up Recovery Date"] is None
    assert result["Elapsed Since Peak"] == 4
    assert result["Follow-up Status"] == "Ongoing"


def test_recovery_within_crisis():
    values = pd.Series([100., 50., 100.])
    episode = {"Peak": 0, "Trough": 1, "Recovery": 2}
    future = pd.Series([.1], index=[3])
    result = calculate_recovery_followup(episode, values, future)
    assert result["Follow-up Recovery Date"] == 2
    assert result["Follow-up Status"] == "Recovered within crisis"


def test_followup_no_drawdown():
    result = calculate_recovery_followup(None, pd.Series([100., 110.]), pd.Series(dtype=float))
    assert result["Follow-up Status"] == "No Drawdown"


@pytest.mark.parametrize("drawdown, days, percent", [
    ([0, -20, -40, -10, 0], 3, 75.),
    ([0, 0, 0, 0], 0, 0.),
    ([0, -10, -20], 2, 100.),
    ([0, 0, -10, 0], 1, 100 / 3),
])
def test_time_underwater(drawdown, days, percent):
    actual_days, actual_pct = calculate_time_underwater(pd.Series(drawdown))
    assert actual_days == days
    assert actual_pct == pytest.approx(percent)


def test_time_underwater_missing_values():
    with pytest.raises(ValueError):
        calculate_time_underwater(pd.Series([0, np.nan]))


def test_recovery_path_stops_at_first_recovery():
    values = pd.Series([100., 80., 50.])
    episode = {"Peak": 0, "Trough": 2, "Recovery": None}
    future = pd.Series([.5, .5, .1], index=[3, 4, 5])
    result = calculate_recovery_followup(episode, values, future)
    path = build_recovery_path("Synthetic", episode, values, future, result)
    assert path["Date"].tolist() == [0, 1, 2, 3, 4]
    assert path["Portfolio Value ($)"].tolist() == pytest.approx([100., 80., 50., 75., 112.5])
    assert path["Phase"].tolist() == ["Crisis window"] * 3 + ["Post-crisis"] * 2
    assert path["Return from Episode Peak (%)"].iloc[-1] == pytest.approx(12.5)


def test_ongoing_path_stops_at_last_observation():
    values = pd.Series([100., 80., 50.])
    episode = {"Peak": 0, "Trough": 2, "Recovery": None}
    future = pd.Series([.1], index=[3])
    result = calculate_recovery_followup(episode, values, future)
    path = build_recovery_path("Synthetic", episode, values, future, result)
    assert path["Date"].iloc[-1] == 3
    assert path["Portfolio Value ($)"].iloc[-1] == pytest.approx(55.)
    assert path["Return from Episode Peak (%)"].iloc[-1] == pytest.approx(-45.)


def test_within_crisis_path_ignores_later_returns():
    values = pd.Series([100., 50., 100., 110.])
    episode = {"Peak": 0, "Trough": 1, "Recovery": 2}
    future = pd.Series([.1], index=[4])
    result = calculate_recovery_followup(episode, values, future)
    path = build_recovery_path("Synthetic", episode, values, future, result)
    assert path["Date"].tolist() == [0, 1, 2]
    assert (path["Phase"] == "Crisis window").all()


def test_no_drawdown_path_empty():
    values = pd.Series([100., 110.])
    assert build_recovery_path("Synthetic", None, values, pd.Series(dtype=float), {}).empty


def test_crisis_replay_integration(monkeypatch):
    # Synthetic weekday prices, no network calls or real market claims.
    dates = pd.bdate_range("2006-01-02", "2025-12-31")
    changes = np.full(len(dates), .001)
    for start, end in [("2008-01-01", "2008-12-31"), ("2020-02-20", "2020-03-23"), ("2022-01-01", "2022-12-31")]:
        changes[(dates >= start) & (dates <= end)] = -.001
    price = 100 * np.cumprod(1 + changes)
    prices = pd.DataFrame({("Close", "SPY"): price, ("Close", "QQQ"): price}, index=dates)
    monkeypatch.setattr("crisis_replay.yf.download", lambda *a, **k: prices)
    results, paths, recovery = run_crisis_replay(include_recovery_paths=True)
    original_results, original_paths = run_crisis_replay()
    pd.testing.assert_frame_equal(results, original_results)
    pd.testing.assert_frame_equal(paths, original_paths)
    assert len(results) == 3
    assert (results["Time Underwater (%)"] == 100).all()
    assert (results["Follow-up Status"] == "Recovered after crisis").all()
    for _, row in results.iterrows():
        path = recovery[recovery["Crisis"] == row["Crisis"]]
        assert path["Date"].iloc[-1] == row["Follow-up Recovery Date"]
        assert len(path) - 1 == row["Follow-up Peak-to-Recovery"]
