import numpy as np
import pandas as pd
import pytest

from ranking_stability import evaluate_ranking_stability


def sample():
    return pd.DataFrame([
        {
            "Confidence": 95,
            "Regime": "High",
            "Model": model,
            "Volatility Window": window,
            "Calibration Window": 126,
            "Mean Quantile Score": score,
            "Mean FZ0 Score": score - 5,
            "Fit Status": "EVALUABLE",
            "FZ0 Status": "EVALUABLE",
        }
        for window, scores in [
            (10, [1, 2, 3]),
            (20, [2, 1, 3]),
            (40, [1, 2, 3]),
        ]
        for model, score in zip(
            ["A", "B", "C"], scores
        )
    ])


def test_output_dimensions():
    summary, rankings = evaluate_ranking_stability(sample())

    assert len(summary) == 6
    assert len(rankings) == 18


def test_mean_rank():
    summary, _ = evaluate_ranking_stability(sample())

    row = summary[
        (summary["Model"] == "A")
        & (summary["Score Type"] == "Quantile")
    ].iloc[0]

    assert np.isclose(row["Mean Rank"], 4 / 3)


def test_first_place_share():
    summary, _ = evaluate_ranking_stability(sample())

    rows = summary[summary["Model"] == "A"]

    assert np.allclose(
        rows["First Place Share (%)"], 200 / 3
    )


def test_rank_range():
    summary, _ = evaluate_ranking_stability(sample())

    rows = summary[summary["Model"] == "C"]

    assert (rows["Best Rank"] == 3).all()
    assert (rows["Worst Rank"] == 3).all()


def test_tied_scores():
    data = sample()

    data.loc[1, "Mean Quantile Score"] = 1

    _, rankings = evaluate_ranking_stability(data)

    tied = rankings[
        (rankings["Volatility Window"] == 10)
        & (rankings["Score Type"] == "Quantile")
        & (rankings["Model"].isin(["A", "B"]))
    ]

    assert (tied["Rank"] == 1.5).all()
    assert (tied["First Place Credit"] == .5).all()


def test_unreliable_comparison():
    data = sample()

    data.loc[0, "Fit Status"] = "UNRELIABLE FIT"
    data.loc[0, "FZ0 Status"] = "UNRELIABLE FIT"

    summary, rankings = evaluate_ranking_stability(data)

    excluded = rankings[
        rankings["Volatility Window"] == 10
    ]

    assert excluded["Rank"].isna().all()
    assert (summary["Complete Comparisons"] == 2).all()


def test_missing_model():
    _, rankings = evaluate_ranking_stability(
        sample().drop(index=0)
    )

    excluded = rankings[
        rankings["Volatility Window"] == 10
    ]

    assert excluded["Rank"].isna().all()


def test_nonfinite_score():
    data = sample()
    data.loc[0, "Mean FZ0 Score"] = np.nan

    _, rankings = evaluate_ranking_stability(data)

    excluded = rankings[
        (rankings["Volatility Window"] == 10)
        & (rankings["Score Type"] == "FZ0")
    ]

    assert excluded["Rank"].isna().all()


def test_duplicate_model():
    data = sample()

    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_ranking_stability(
            pd.concat([data, data.iloc[:1]])
        )


def test_incomplete_data():
    with pytest.raises(ValueError, match="Incomplete"):
        evaluate_ranking_stability(
            sample().drop(columns="Model")
        )


def test_first_place_accounting():
    summary, _ = evaluate_ranking_stability(sample())

    totals = summary.groupby(
        "Score Type"
    )["First Place Share (%)"].sum()

    assert np.allclose(totals, 100)


def test_order_independence():
    first, _ = evaluate_ranking_stability(sample())

    second, _ = evaluate_ranking_stability(
        sample().sample(frac=1, random_state=42)
    )

    pd.testing.assert_frame_equal(first, second)
