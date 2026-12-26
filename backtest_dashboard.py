import streamlit as st
import numpy as np


def render_backtest_validation(summary, forecasts=None, historical=None, *, show_heading=True):
    if show_heading:
        st.subheader("Advanced Statistical Validation")

    var_tab, es_tab, history_tab, performance_tab, regime_tab, sensitivity_tab = st.tabs(
        [
            "VaR coverage",
            "ES calibration",
            "Forecast history",
            "Forecast performance",
            "Market regimes",
            "Sensitivity & robustness",
        ]
    )

    with var_tab:
        columns = [
            "Model",
            "Confidence",
            "Observations",
            "Breaches",
            "Expected (%)",
            "Observed (%)",
            "P-value",
            "Verdict",
            "Exact Coverage P-value",
            "Exact Coverage Verdict",
            "Independence Verdict",
            "Conditional Coverage Verdict",
        ]

        available = [col for col in columns if col in summary.columns]

        st.dataframe(
            summary[available],
            hide_index=True,
        )

    with es_tab:
        if "Mean ES (return)" not in summary.columns:
            st.info("Regenerate backtest results to enable ES diagnostics.")
        else:
            columns = [
                "Model",
                "Confidence",
                "Observations",
                "Mean ES (return)",
                "Mean ES Calibration Residual (return)",
                "ES HAC Std Error (return)",
                "ES HAC P-value",
                "ES HAC CI Lower (return)",
                "ES HAC CI Upper (return)",
                "ES HAC Verdict",
                "ES HAC Note",
            ]

            available = [col for col in columns if col in summary.columns]

            st.dataframe(
                summary[available],
                hide_index=True,
            )

            st.caption(
                "Losses and residuals are expressed as decimal returns. "
                "HAC inference is asymptotic. "
                "Non-rejection does not establish model validity."
            )

    with history_tab:
        required = {
            "Model",
            "Confidence",
            "Observation",
            "Actual Loss (return)",
            "VaR (return)",
            "ES (return)",
        }

        if (
            forecasts is None
            or forecasts.empty
            or not required.issubset(forecasts.columns)
        ):
            st.info("Forecast history is unavailable.")
        else:
            model = st.selectbox(
                "Model",
                forecasts["Model"].unique(),
                key="validation_model",
            )

            confidence = st.selectbox(
                "Confidence (%)",
                sorted(forecasts["Confidence"].unique()),
                key="validation_confidence",
            )

            selected = forecasts[
                (forecasts["Model"] == model) & (forecasts["Confidence"] == confidence)
            ].sort_values("Observation")

            chart = (
                selected.set_index("Observation")[
                    [
                        "Actual Loss (return)",
                        "VaR (return)",
                        "ES (return)",
                    ]
                ]
                * 100
            )

            st.line_chart(
                chart.rename(
                    columns={
                        "Actual Loss (return)": "Actual loss (%)",
                        "VaR (return)": "VaR (%)",
                        "ES (return)": "ES (%)",
                    }
                )
            )

    with performance_tab:
        from forecast_performance_dashboard import render_forecast_performance

        render_forecast_performance(forecasts)

    with regime_tab:
        from regime_dashboard import render_market_regimes

        if historical is None:
            render_market_regimes(forecasts)
        else:
            render_market_regimes(forecasts, historical=historical)

    with sensitivity_tab:
        from sensitivity_dashboard import render_sensitivity

        if historical is None:
            render_sensitivity(forecasts)
        else:
            render_sensitivity(forecasts, historical=historical)




if __name__ == "__main__":
    from advanced_backtest import run_backtest

    st.set_page_config(
        page_title="Axiom Risk Auditor",
        layout="wide",
    )

    st.title("AXIOM RISK AUDITOR")

    st.warning("Synthetic demonstration data. Not historical market results.")

    @st.cache_data
    def demo_backtest():
        rng = np.random.default_rng(42)

        returns = rng.normal(0.0003, 0.01, 472)

        return run_backtest(
            returns,
            window=252,
            return_forecasts=True,
        )

    with st.spinner("Generating rolling model forecasts..."):
        summary, forecasts = demo_backtest()

    render_backtest_validation(summary, forecasts)
