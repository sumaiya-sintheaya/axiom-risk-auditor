"""Interactive historical market regime diagnostics."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from regime_audit import run_regime_audit


@st.cache_data
def load_regime_results(historical, forecasts):
    return run_regime_audit(historical, forecasts)


def render_market_regimes(forecasts, historical=None):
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
                st.info(
                    "Historical benchmark snapshot unavailable. "
                    "Regime analysis requires aligned historical returns."
                )
                return

            returns = pd.read_csv(
                path, index_col=0, parse_dates=True
            ).sort_index()

            historical = (
                returns[["SPY", "QQQ"]]
                @ np.array([0.5, 0.5])
            )

        summary, scored, regimes, diagnostics, correlations = (
            run_regime_audit(historical, forecasts) if supplied
            else load_regime_results(historical, forecasts)
        )

    except (ValueError, KeyError, OSError) as error:
        st.warning(f"Regime analysis unavailable: {error}")
        return

    st.markdown("**Historical Market Regime Analysis**")

    st.caption(
        ("Current data source, fixed 50/50 benchmark. " if supplied else "50/50 SPY-QQQ historical benchmark. ") +
        "20-day annualized volatility with adaptive "
        "126-day calibration thresholds. "
        "Classification uses strictly prior information."
    )

    distribution = (
        scored[["Observation", "Regime"]]
        .drop_duplicates()["Regime"]
        .value_counts()
    )

    columns = st.columns(3)

    for column, regime in zip(
        columns, ["Low", "Normal", "High"]
    ):
        count = int(distribution.get(regime, 0))

        column.metric(
            f"{regime} volatility",
            f"{count:,}",
            f"{100 * count / distribution.sum():.1f}% of sample",
            delta_color="off",
        )

    st.markdown("**Historical volatility and adaptive thresholds**")

    chart = regimes.set_index("Observation")[[
        "Annualized Volatility",
        "Lower Threshold",
        "Upper Threshold",
    ]] * 100

    chart.index = historical.index
    chart.index.name = "Date"

    st.line_chart(chart)

    left, right = st.columns(2)

    confidence = left.selectbox(
        "Regime confidence (%)",
        sorted(summary["Confidence"].unique()),
        key="regime_confidence",
    )

    regime = right.selectbox(
        "Market regime",
        ["All", "Low", "Normal", "High"],
        key="regime_selection",
    )

    selected = summary[
        summary["Confidence"] == confidence
    ]

    if regime != "All":
        selected = selected[
            selected["Regime"] == regime
        ]

    st.markdown("**Regime-specific forecast evaluation**")

    st.dataframe(
        selected,
        hide_index=True,
    )

    st.caption(
        "Regime-specific results are descriptive. "
        "Sparse expected breaches and nonconverged fits "
        "are explicitly flagged. Lower breach rates "
        "alone do not establish better calibration."
    )

    st.markdown("**Volatility dependence diagnostics**")

    st.dataframe(diagnostics, hide_index=True)

    chart = correlations.pivot(
        index="Lag",
        columns="Series",
        values="Autocorrelation",
    )

    st.line_chart(chart)

    st.caption(
        "Ljung-Box tests with Holm correction across "
        "nine tests. Significant dependence in squared "
        "or absolute returns supports volatility "
        "clustering, but does not establish the validity "
        "of a particular GARCH specification."
    )
