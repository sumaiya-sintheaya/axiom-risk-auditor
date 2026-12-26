import streamlit as st
import numpy as np
import pandas as pd

from multi_asset_engine import load_asset_returns, construct_portfolio

from risk_metrics import calculate_risk


def render_multi_asset(generate_returns, supplied_returns=None, data_key=None):
    st.subheader("Custom Multi-Asset Portfolio Audit")

    public_mode = supplied_returns is not None
    if public_mode:
        if st.session_state.get("multi_asset_source") != data_key:
            st.session_state.pop("multi_asset_results", None)
            st.session_state["multi_asset_source"] = data_key
        st.caption("Only assets in the current data source are available. No market-data requests are made.")
        st.write("Available assets: " + ", ".join(supplied_returns.columns))
        defaults = list(supplied_returns.columns[:4])
        default_tickers = ", ".join(defaults)
        default_weights = ", ".join([str(100 / len(defaults))] * len(defaults))
    else:
        default_tickers = "SPY, QQQ, GLD, TLT"
        default_weights = "25, 25, 25, 25"

    with st.form("multi_asset_form"):
        ticker_input = st.text_input("Asset tickers", value=default_tickers)

        weight_input = st.text_input("Portfolio weights (%)", value=default_weights)

        capital = st.number_input(
            "Portfolio starting capital ($)",
            min_value=100,
            max_value=10000000,
            value=10000,
        )

        days = st.selectbox("Multi-asset trading horizon", [1, 21, 252], index=2)

        confidence = st.selectbox("Multi-asset confidence level (%)", [95, 99], index=1)

        submitted = st.form_submit_button("Run Multi-Asset Risk Audit")

    if submitted:
        st.session_state.pop("multi_asset_results", None)

        try:
            tickers = [x.strip() if public_mode else x.strip().upper() for x in ticker_input.split(",")]

            weights = np.array(
                [float(x.strip()) / 100 for x in weight_input.split(",")]
            )

            if not 2 <= len(tickers) <= 8:
                raise ValueError("Enter between 2 and 8 assets.")

            if any(not ticker for ticker in tickers):
                raise ValueError("Empty ticker detected.")

            if len(tickers) != len(weights):
                raise ValueError("Each asset requires one weight.")

            if not np.isfinite(weights).all():
                raise ValueError("Invalid weights.")

            if np.any(weights < 0):
                raise ValueError("Negative weights not supported.")

            if not np.isclose(weights.sum(), 1):
                raise ValueError("Portfolio weights must total 100%.")

            with st.spinner("Running portfolio audit..."):
                if public_mode:
                    if len(set(tickers)) != len(tickers) or not set(tickers).issubset(supplied_returns.columns):
                        raise ValueError("Select distinct assets from the supplied data source.")
                    returns = supplied_returns[tickers]
                else:
                    returns = load_asset_returns(tickers)

                historical = construct_portfolio(returns, weights)

                models = [
                    "Normal Monte Carlo",
                    "Historical Bootstrap",
                    "Student-t Monte Carlo",
                    "GARCH Monte Carlo",
                    "GARCH Student-t",
                ]

                comparison = []

                for model in models:
                    samples = generate_returns(model, historical, (5000, days))

                    if not np.isfinite(samples).all():
                        raise ValueError("Invalid simulation")

                    if np.any(samples <= -1):
                        raise ValueError("Return below -100%")

                    values = capital * np.prod(1 + samples, axis=1)

                    if not np.isfinite(values).all():
                        raise ValueError("Invalid final values")

                    risk = calculate_risk(capital, values, confidence)

                    comparison.append(
                        {
                            "Model": model,
                            "VaR ($)": risk["value_at_risk"],
                            "Expected Shortfall ($)": risk["expected_shortfall"],
                            "Probability of Loss (%)": risk["probability_of_loss"],
                        }
                    )

                st.session_state["multi_asset_results"] = {
                    "comparison": pd.DataFrame(comparison),
                    "correlation": returns.corr(),
                    "volatility": historical.std(ddof=1) * 100,
                    "observations": len(historical),
                    "allocation": pd.DataFrame(
                        {"Asset": tickers, "Weight (%)": weights * 100}
                    ),
                    "capital": capital,
                    "days": days,
                    "confidence": confidence,
                }

        except Exception as error:
            st.error(f"Portfolio audit failed: {error}")

    result = st.session_state.get("multi_asset_results")

    if result is not None:
        st.caption(
            f"Last completed audit: "
            f"${result['capital']:,.2f} | "
            f"{result['days']} trading days | "
            f"{result['confidence']}% confidence"
        )

        st.metric(
            "Calibration daily portfolio volatility" if public_mode else "Historical daily portfolio volatility", f"{result['volatility']:.4f}%"
        )

        st.dataframe(result["allocation"], hide_index=True)

        st.subheader("Multi-Asset Model Comparison")

        st.dataframe(result["comparison"].round(2), hide_index=True)

        st.subheader("Multi-Asset Correlation Matrix")

        st.dataframe(result["correlation"].round(4))

        st.caption(
            f"{result['observations']:,} " + ("calibration observations. " if public_mode else "historical observations. ") +
            "5,000 simulations per model. "
            "Daily rebalancing. Trading costs excluded."
        )

    st.caption(
        "This audit uses its own portfolio settings. "
        "Submit the form again after changing inputs."
    )
