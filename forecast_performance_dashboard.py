import streamlit as st

from forecast_evaluation import evaluate_forecasts
from forecast_comparison import compare_forecasts


def render_forecast_performance(forecasts):
    if forecasts is None or forecasts.empty:
        st.info("Forecast performance data is unavailable.")
        return

    try:
        summary, _ = evaluate_forecasts(forecasts)
        comparison = compare_forecasts(forecasts)
    except ValueError as error:
        st.warning(f"Forecast performance unavailable: {error}")
        return

    left, right = st.columns(2)

    confidence = left.selectbox(
        "Confidence (%)",
        sorted(summary["Confidence"].unique()),
        key="forecast_performance_level",
    )

    metric = right.selectbox(
        "Scoring method",
        ["Quantile Score", "FZ0 Score"],
        key="forecast_performance_metric",
    )

    if metric == "Quantile Score":
        score = "Mean Quantile Score"
        rank = "VaR Rank"
        status = "VaR Score Status"
    else:
        score = "Mean FZ0 Score"
        rank = "FZ0 Rank"
        status = "FZ0 Score Status"

    selected = summary[
        summary["Confidence"] == confidence
    ].sort_values(rank, na_position="last")

    st.markdown("**Out-of-sample forecast performance**")

    st.dataframe(
        selected[[
            rank, "Model", "Observations",
            score, status, "Nonconverged Forecasts",
        ]],
        hide_index=True,
    )

    st.caption(
        "Lower mean scores indicate better observed forecast "
        "performance. Rankings are descriptive, not proof "
        "of statistical superiority."
    )

    pairs = comparison[
        (comparison["Confidence"] == confidence)
        & (comparison["Score"] == metric)
    ]

    st.markdown("**Pairwise predictive accuracy**")

    st.dataframe(
        pairs[[
            "Model A", "Model B", "Mean Score Difference",
            "Test Statistic", "P-value", "Holm P-value",
            "Verdict", "Statistically Favored Model",
        ]],
        hide_index=True,
    )

    st.caption(
        f"HAC inference with Holm correction across "
        f"{len(comparison)} planned comparisons. "
        "Negative differences favor Model A; positive "
        "differences favor Model B. Non-rejection does "
        "not establish equivalent predictive performance."
    )
