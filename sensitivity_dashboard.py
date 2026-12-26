"""Interactive regime sensitivity and ranking diagnostics."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from regime_audit import run_regime_audit
from regime_sensitivity import (
    evaluate_sensitivity,
    summarize_robustness,
)
from ranking_stability import evaluate_ranking_stability


def compute_sensitivity_results(historical, forecasts):
    run_regime_audit(historical, forecasts)

    results, assignments = evaluate_sensitivity(
        historical, forecasts
    )

    robustness = summarize_robustness(results)

    stability, rankings = evaluate_ranking_stability(
        results
    )

    return results, assignments, robustness, stability


@st.cache_data
def load_sensitivity_results(historical, forecasts):
    return compute_sensitivity_results(historical, forecasts)

def render_sensitivity(forecasts, historical=None):
    if forecasts is None or forecasts.empty:
        st.info("Forecast data is unavailable.")
        return

    supplied = historical is not None
    try:
        if not supplied:
            path = Path(
                "data_private/benchmark-20261204-153125/"
                "historical_returns.csv"
            )

            if not path.exists():
                st.info("Historical benchmark snapshot unavailable.")
                return

            returns = pd.read_csv(
                path, index_col=0, parse_dates=True
            ).sort_index()

            historical = (
                returns[["SPY", "QQQ"]]
                @ np.array([0.5, 0.5])
            )

        results, assignments, robustness, stability = (
            compute_sensitivity_results(historical, forecasts) if supplied
            else load_sensitivity_results(historical, forecasts)
        )

    except (ValueError, KeyError, OSError) as error:
        st.warning(f"Sensitivity analysis unavailable: {error}")
        return

    st.markdown("**Market Regime Sensitivity and Robustness**")

    st.caption(
        "Nine predefined configurations combining "
        "10, 20 and 40-day volatility windows with "
        "63, 126 and 252-day calibration windows. "
        "All configurations use a common forecast period."
    )

    columns = st.columns(3)

    columns[0].metric(
        "Configurations",
        len(results[[
            "Volatility Window",
            "Calibration Window",
        ]].drop_duplicates()),
    )

    columns[1].metric(
        "Common observations",
        int(results["Common Sample Size"].iloc[0]),
    )

    columns[2].metric(
        "Regime assignments",
        f"{len(assignments):,}",
    )

    left, right = st.columns(2)

    confidence = left.selectbox(
        "Sensitivity confidence (%)",
        sorted(results["Confidence"].unique()),
        index=len(results["Confidence"].unique()) - 1,
        key="sensitivity_confidence",
    )

    regime = right.selectbox(
        "Sensitivity market regime",
        ["High", "Normal", "Low"],
        key="sensitivity_regime",
    )

    selected = robustness[
        (robustness["Confidence"] == confidence)
        & (robustness["Regime"] == regime)
    ].sort_values("Mean Absolute Coverage Gap (pp)")

    st.markdown("**Coverage robustness**")

    st.dataframe(
        selected[[
            "Model",
            "Reliable Configurations",
            "Minimum Observations",
            "Maximum Observations",
            "Minimum Breach Rate (%)",
            "Maximum Breach Rate (%)",
            "Mean Absolute Coverage Gap (pp)",
        ]],
        hide_index=True,
    )

    metric = st.selectbox(
        "Ranking score",
        ["Quantile", "FZ0"],
        key="sensitivity_score",
    )

    ranked = stability[
        (stability["Confidence"] == confidence)
        & (stability["Regime"] == regime)
        & (stability["Score Type"] == metric)
    ].sort_values("Mean Rank")

    st.markdown("**Model ranking stability**")

    st.dataframe(
        ranked[[
            "Model",
            "Complete Comparisons",
            "Mean Rank",
            "Best Rank",
            "Worst Rank",
            "First Place Share (%)",
        ]],
        hide_index=True,
    )

    st.bar_chart(
        ranked.set_index("Model")[
            "First Place Share (%)"
        ]
    )

    st.markdown("**Configuration-level results**")

    detailed = results[
        (results["Confidence"] == confidence)
        & (results["Regime"] == regime)
    ]

    st.dataframe(
        detailed[[
            "Model",
            "Volatility Window",
            "Calibration Window",
            "Observations",
            "Observed (%)",
            "Coverage Gap (pp)",
            "Mean Quantile Score",
            "Mean FZ0 Score",
            "Fit Status",
            "FZ0 Status",
            "Sample Warning",
        ]],
        hide_index=True,
    )

    st.caption(
        "Rankings are descriptive. Configurations share "
        "historical observations and are not independent "
        "experiments. Sensitivity analysis changes regime "
        "definitions without refitting forecasting models. "
        "Consistent rankings do not establish statistical "
        "superiority or future performance."
    )
