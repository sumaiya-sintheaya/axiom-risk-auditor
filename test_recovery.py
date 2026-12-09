import pandas as pd
from crisis_replay import calculate_recovery_episodes


def test_complete_recovery():
    drawdown = pd.Series([0, -20, -40, -10, 0])
    episodes = calculate_recovery_episodes(drawdown)

    assert len(episodes) == 1
    assert episodes[0]["Peak-to-Recovery"] == 4
    assert episodes[0]["Trough-to-Recovery"] == 2
    assert episodes[0]["Status"] == "Recovered"


def test_ongoing_drawdown():
    drawdown = pd.Series([0, -10, -20])
    episodes = calculate_recovery_episodes(drawdown)

    assert episodes[0]["Recovery"] is None
    assert episodes[0]["Peak-to-Recovery"] is None
    assert episodes[0]["Status"] == "Ongoing"


def test_flat_portfolio():
    drawdown = pd.Series([0, 0, 0, 0])
    assert calculate_recovery_episodes(drawdown) == []


def test_multiple_episodes():
    drawdown = pd.Series([0, -10, 0, -30, 0])
    episodes = calculate_recovery_episodes(drawdown)

    assert len(episodes) == 2
    assert episodes[1]["Trough"] == 3


def test_repeated_peaks():
    drawdown = pd.Series([0, 0, -20, 0])
    episodes = calculate_recovery_episodes(drawdown)

    assert episodes[0]["Peak"] == 1
    assert episodes[0]["Peak-to-Recovery"] == 2
