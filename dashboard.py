import streamlit as st
import numpy as np
import pandas as pd
import os


from risk_metrics import calculate_risk

st.set_page_config(page_title="Axiom Risk Auditor", page_icon="📊", layout="wide")

st.title("AXIOM RISK AUDITOR")
st.caption("Quantitative Financial Risk Intelligence | v0.4.0")
st.caption("© 2026 Sheikh Sumaiya Sintheaya · Source-available software · [PolyForm Noncommercial 1.0.0](https://github.com/sumaiya-sintheaya/axiom-risk-auditor/blob/main/LICENSE) · [Copyright and licensing](https://github.com/sumaiya-sintheaya/axiom-risk-auditor/blob/main/COPYRIGHT.md)")
# Explicit public deployment mode. The local/private benchmark path is unchanged.
PUBLIC_MODE = os.getenv("AXIOM_PUBLIC_MODE") == "1"
if not PUBLIC_MODE:
    try:
        PUBLIC_MODE = str(st.secrets.get("AXIOM_PUBLIC_MODE", "0")) == "1"
    except Exception:
        # The private workflow does not require a Streamlit secrets file.
        pass

if PUBLIC_MODE:
    from public_data import (
        demo_returns, parse_authorized_returns, source_key,
        equal_weight_benchmark, rolling_benchmark, replay_windows,
    )

    st.sidebar.header("Data source")
    source_choice = st.sidebar.radio(
        "Calibration data",
        ["Fictional demonstration data", "Upload authorized daily returns CSV"],
        key="public_data_source",
    )
    synthetic = source_choice == "Fictional demonstration data"
    if synthetic:
        returns = demo_returns()
        data_key = source_key()
        source_label = "Fictional, seeded demonstration data (not market returns)"
        st.warning(
            "FULL-ENGINE DEMONSTRATION • All calculations use fictional assets, "
            "not SPY, QQQ or historical market performance. Dates are a fictional "
            "observation index. No market-data provider is contacted."
        )
    else:
        # Uploaded data and any derived results are only used in this browser session;
        # do not write them to files or use a shared Streamlit data cache.
        st.warning(
            "Uploaded data is processed by this hosted server. Upload only data you "
            "are authorized to send and analyze here; never upload confidential data. "
            "AXIOM does not write public-mode uploads to application files or a shared data cache."
        )
        st.sidebar.caption(
            "UTF-8 CSV: Date (YYYY-MM-DD), then 2–8 asset columns of aligned decimal "
            "daily returns (0.01 = 1%); 350–6,000 rows; maximum 2 MB."
        )
        allowed = st.sidebar.checkbox("I have permission to upload and analyze this data.")
        uploaded = st.sidebar.file_uploader("Authorized daily returns CSV", type=["csv"])
        if not allowed or uploaded is None:
            st.session_state.pop("public_diagnostics", None)
            st.session_state.pop("public_diagnostics_source", None)
            st.session_state.pop("multi_asset_results", None)
            st.info("Confirm authorization and upload a valid CSV, or use the fictional demonstration.")
            st.stop()
        try:
            content = uploaded.getvalue()
            returns = parse_authorized_returns(content)
            data_key = source_key(content)
        except ValueError as error:
            st.session_state.pop("public_diagnostics", None)
            st.session_state.pop("public_diagnostics_source", None)
            st.session_state.pop("multi_asset_results", None)
            st.error(f"CSV rejected: {error}")
            st.stop()
        source_label = "Visitor-supplied authorized daily returns (not independently authenticated)"
        st.info(source_label)

    asset_a, asset_b = map(str, returns.columns[:2])
    benchmark = equal_weight_benchmark(returns)
    backtest_benchmark = rolling_benchmark(returns)
    benchmark_label = f"Fixed 50% {asset_a} / 50% {asset_b} benchmark"
    st.caption(f"{source_label} · {len(returns):,} aligned observations · {len(returns.columns)} assets")
    if st.session_state.get("public_diagnostics_source") != data_key:
        st.session_state["public_diagnostics_source"] = data_key
        st.session_state["public_diagnostics"] = {}

    def public_result(name, compute, label=None):
        """Session-scoped results, computed only with an explicit request if expensive."""
        results = st.session_state["public_diagnostics"]
        if name not in results:
            if label is not None and not st.button(label, key=f"public_run_{name}"):
                return None
            try:
                with st.spinner(f"Computing {name} with the original AXIOM engines..."):
                    results[name] = compute()
            except Exception as error:
                st.warning(f"{name} unavailable ({type(error).__name__}). The original numerical engine did not finish successfully; no replacement result is shown.")
                return None
        return results[name]
else:
    asset_a, asset_b = "SPY", "QQQ"
    source_label = "Historical data source: preserved snapshot or authorized Yahoo Finance retrieval"
    benchmark_label = "Benchmark portfolio: 50% SPY / 50% QQQ"



@st.cache_data
def load_returns():
    from market_data import returns

    return returns.copy()


# User controls

st.sidebar.header("Portfolio Configuration")

capital = st.sidebar.number_input(
    "Initial investment ($)", min_value=100, max_value=10000000, value=10000
)

spy_weight = st.sidebar.slider(f"{asset_a} allocation (%)", 0, 100, 50)

qqq_weight = 100 - spy_weight

st.sidebar.write(f"{asset_b} allocation: {qqq_weight}%")

days = st.sidebar.selectbox("Trading days", [1, 21, 252], index=2)

confidence = st.sidebar.selectbox("Confidence level (%)", [95, 99])

model = st.sidebar.selectbox(
    "Probability model",
    [
        "Normal Monte Carlo",
        "Historical Bootstrap",
        "Student-t Monte Carlo",
        "GARCH Monte Carlo",
        "GARCH Student-t",
    ],
)

# Historical data

if not PUBLIC_MODE:
    try:
        returns = load_returns()
    except Exception as error:
        st.error(f"Market data unavailable: {error}")
        st.stop()

weights = np.array([spy_weight / 100, qqq_weight / 100])

historical = returns[[asset_a, asset_b]].to_numpy() @ weights

rng = np.random.default_rng(42)

shape = (5000, days)


def generate_returns(model_name, historical, shape):
    rng = np.random.default_rng(42)

    mu = historical.mean()
    sigma = historical.std(ddof=1)

    if model_name == "Normal Monte Carlo":
        return rng.normal(mu, sigma, size=shape)

    elif model_name == "Student-t Monte Carlo":
        df = 5

        return mu + sigma * np.sqrt((df - 2) / df) * rng.standard_t(df, size=shape)

    elif model_name == "GARCH Monte Carlo":
        from garch_engine import fit_garch
        from garch_simulation import simulate_garch

        fitted = fit_garch(historical)

        return simulate_garch(fitted, shape)

    elif model_name == "GARCH Student-t":
        from garch_student_engine import fit_garch_student, simulate_garch_student

        fitted = fit_garch_student(historical)

        return simulate_garch_student(fitted, shape)

    elif model_name == "Historical Bootstrap":
        return rng.choice(historical, size=shape, replace=True)

    else:
        raise ValueError("Unknown probability model")


try:
    simulated = generate_returns(model, historical, shape)
except Exception as error:
    if not PUBLIC_MODE:
        raise
    st.error(f"Selected model could not complete ({type(error).__name__}). Select another model or data source.")
    st.stop()
if not np.isfinite(simulated).all() or np.any(simulated <= -1):
    st.error("Invalid simulated return detected.")
    st.stop()

final_values = capital * np.prod(1 + simulated, axis=1)
if PUBLIC_MODE and not np.isfinite(final_values).all():
    st.error("Nonfinite terminal portfolio values. Select a shorter horizon or a valid data source.")
    st.stop()

risk = calculate_risk(capital, final_values, confidence)


# Financial dashboard

import altair as alt

st.subheader("Portfolio Risk Overview")

a, b = st.columns(2)
c, d = st.columns(2)

a.metric("Average final value", f"${risk['average_value']:,.2f}")

b.metric("Probability of loss", f"{risk['probability_of_loss']:.2f}%")

c.metric(f"{confidence}% Value at Risk", f"${risk['value_at_risk']:,.2f}")

d.metric("Expected Shortfall", f"${risk['expected_shortfall']:,.2f}")

# Visualization

st.subheader("Simulated Portfolio Distribution")

counts, edges = np.histogram(final_values, bins=60)

chart_data = pd.DataFrame(
    {"lower": edges[:-1], "upper": edges[1:], "Frequency": counts}
)

chart = (
    alt.Chart(chart_data.assign(baseline=0))
    .mark_rect(color="#C5A572", stroke="#101827", strokeWidth=0.8)
    .encode(
        x=alt.X(
            "lower:Q",
            title="Final Portfolio Value ($)",
            scale=alt.Scale(zero=False),
            axis=alt.Axis(format="$,.0f", labelAngle=0, tickCount=6),
        ),
        x2="upper",
        y=alt.Y("Frequency:Q", scale=alt.Scale(zero=True)),
        y2="baseline",
        tooltip=[
            alt.Tooltip("lower:Q", format="$,.2f"),
            alt.Tooltip("upper:Q", format="$,.2f"),
            alt.Tooltip("Frequency:Q"),
        ],
    )
    .properties(height=320)
)
st.altair_chart(chart, width="stretch")

st.write(f"Starting capital: ${capital:,.2f}")

st.write(f"VaR threshold: ${capital - risk['value_at_risk']:,.2f}")


st.subheader("Calibration Asset Correlation" if PUBLIC_MODE else "Historical Asset Correlation")
st.dataframe(returns.corr().round(4))

st.caption(
    "5,000 simulated scenarios. " +
    (f"Calibration: {source_label}. " if PUBLIC_MODE else "Historical calibration: 2021–2025. ") +
    "Assumes daily rebalancing. "
    "Constant-volatility models assume independent daily returns. "
    "GARCH models allow time-varying conditional volatility. "
    "Educational research prototype."
)
st.divider()
st.subheader("Comparative Risk Audit")

comparison = []

for model_name in [
    "Normal Monte Carlo",
    "Historical Bootstrap",
    "Student-t Monte Carlo",
    "GARCH Monte Carlo",
    "GARCH Student-t",
]:
    try:
        samples = generate_returns(model_name, historical, shape)
        if not np.isfinite(samples).all() or np.any(samples <= -1):
            if not PUBLIC_MODE:
                st.error("Invalid simulated return detected.")
                st.stop()
            raise ValueError("Invalid simulated return")
        outcomes = capital * np.prod(1 + samples, axis=1)
        result = calculate_risk(capital, outcomes, confidence)
    except Exception as error:
        if not PUBLIC_MODE:
            raise
        st.warning(f"{model_name} unavailable ({type(error).__name__}); no substitute estimates are shown.")
        comparison.append({"Model": model_name, "VaR ($)": np.nan,
                           "Expected Shortfall ($)": np.nan, "Probability of Loss (%)": np.nan})
        continue

    comparison.append(
        {
            "Model": model_name,
            "VaR ($)": result["value_at_risk"],
            "Expected Shortfall ($)": result["expected_shortfall"],
            "Probability of Loss (%)": result["probability_of_loss"],
        }
    )

comparison_df = pd.DataFrame(comparison)

st.dataframe(comparison_df.round(2), hide_index=True)

normal_es = comparison[0]["Expected Shortfall ($)"]
bootstrap_es = comparison[1]["Expected Shortfall ($)"]

if normal_es > 0 and np.isfinite(bootstrap_es):
    disagreement = ((bootstrap_es - normal_es) / normal_es) * 100

    st.metric(
        "Historical vs Normal Expected Shortfall Difference", f"{disagreement:+.2f}%"
    )

st.caption(
    "Model disagreement indicates sensitivity "
    "to modelling assumptions, not which "
    "model is necessarily correct."
)
import math
from statistics import NormalDist

st.divider()
st.subheader("Statistical Model Validation")

window = 252
validation = []

for level in [95, 99]:
    expected_rate = (100 - level) / 100
    z = NormalDist().inv_cdf(level / 100)

    normal_breaches = 0
    historical_breaches = 0

    for i in range(window, len(historical)):
        past = historical[i - window : i]
        actual_loss = -capital * historical[i]

        normal_var = capital * (z * np.std(past, ddof=1) - np.mean(past))

        historical_var = np.percentile(-capital * past, level)

        normal_breaches += int(actual_loss > normal_var)

        historical_breaches += int(actual_loss > historical_var)

    observations = len(historical) - window

    for name, breaches in [
        ("Normal", normal_breaches),
        ("Historical", historical_breaches),
    ]:
        observed = breaches / observations
        lr = 0

        if breaches > 0:
            lr += breaches * math.log(observed / expected_rate)

        if breaches < observations:
            lr += (observations - breaches) * math.log(
                (1 - observed) / (1 - expected_rate)
            )

        p = math.erfc(math.sqrt(max(0, lr)))

        validation.append(
            {
                "Model": name,
                "Confidence": f"{level}%",
                "Breaches": breaches,
                "Expected rate": f"{expected_rate:.2%}",
                "Observed rate": f"{observed:.2%}",
                "P-value": f"{p:.8f}",
                "Verdict": ("REJECTED" if p < 0.05 else "NOT REJECTED"),
            }
        )

st.dataframe(pd.DataFrame(validation), hide_index=True)

st.caption(
    f"{observations:,} out-of-sample observations. "
    "252-day rolling window. "
    "One-day VaR coverage tested at "
    "5% statistical significance."
)

st.info(
    "A rejected model has a breach frequency "
    "statistically inconsistent with its "
    "stated confidence level."
)
st.divider()
from backtest_dashboard import render_backtest_validation

if PUBLIC_MODE:
    st.subheader("Advanced Statistical Validation")
    st.caption(
        f"{benchmark_label}. Latest {len(backtest_benchmark):,} observations "
        "at most; 252-day rolling estimation; one-day forecasts. "
        "The rolling five-model analysis includes repeated GARCH fits and may take time. "
        "Nonconverged fits with finite forecasts are flagged as unreliable, never treated as validated."
    )
    from advanced_backtest import run_backtest
    result = public_result(
        "advanced backtest",
        lambda: run_backtest(backtest_benchmark, window=252, return_forecasts=True, allow_nonconverged=True),
        "Run advanced statistical validation",
    )
    if result is not None:
        advanced_results, advanced_forecasts = result
        try:
            render_backtest_validation(advanced_results, advanced_forecasts, historical=backtest_benchmark, show_heading=False)
            with st.expander("Complete statistical results"):
                st.dataframe(advanced_results.rename(columns={"Verdict": "Kupiec Verdict"}), hide_index=True)
            st.caption("Kupiec, Christoffersen, ES calibration, forecast performance, regime analysis and sensitivity use the same aligned data.")
        except Exception as error:
            st.warning(f"An advanced visualization could not render ({type(error).__name__}). The complete statistical results remain available below.")
            st.dataframe(advanced_results, hide_index=True)
else:
    try:
        advanced_results = pd.read_csv(
            "advanced_backtest_results.csv"
        )

        try:
            advanced_forecasts = pd.read_csv(
                "advanced_backtest_forecasts.csv"
            )
        except FileNotFoundError:
            advanced_forecasts = None

        render_backtest_validation(
            advanced_results, advanced_forecasts
        )

        with st.expander("Complete statistical results"):
            st.dataframe(
                advanced_results.rename(
                    columns={"Verdict": "Kupiec Verdict"}
                ),
                hide_index=True,
            )

        st.caption(
            "Benchmark portfolio: 50% SPY / 50% QQQ. "
            "252-day rolling estimation window."
        )

        st.info(
            "Kupiec tests breach frequency. "
            "Christoffersen tests breach independence "
            "and conditional coverage. "
            "ES diagnostics assess joint VaR-ES calibration. "
            "Not rejected does not prove model validity."
        )

    except FileNotFoundError:
        st.subheader("Advanced Statistical Validation")
        st.warning(
            "Run advanced_backtest.py to generate results."
        )

st.divider()

st.subheader("Monte Carlo Convergence Diagnostics")

if PUBLIC_MODE:
    from convergence_engine import run_convergence
    st.caption(benchmark_label + ". Convergence uses one-day 99% risk on the selected data source.")
    convergence = public_result(
        "Monte Carlo convergence",
        lambda: run_convergence(benchmark.to_numpy()),
        "Run Monte Carlo convergence diagnostics",
    )
else:
    convergence = pd.read_csv("convergence_results.csv")

if convergence is not None:
    st.dataframe(convergence.round(4), hide_index=True)

    convergence_metric = st.selectbox(
        "Convergence risk metric", ["VaR SD ($)", "ES SD ($)"], key="convergence_metric"
    )

    convergence_chart = (
        alt.Chart(convergence)
        .mark_line(point=True)
        .encode(
            x=alt.X(
                "Simulations:Q",
                title="Number of simulations",
                scale=alt.Scale(type="log"),
                axis=alt.Axis(values=[5000, 20000, 100000], format=",.0f"),
            ),
            y=alt.Y(f"{convergence_metric}:Q", title="Across-run standard deviation ($)"),
            color=alt.Color("Model:N"),
            tooltip=["Model:N", "Simulations:Q", f"{convergence_metric}:Q"],
        )
        .properties(height=320)
    )

    st.altair_chart(convergence_chart, width="stretch")

    st.caption(
        "Benchmark convergence experiment. "
        "Four probability models evaluated at "
        "5,000, 20,000 and 100,000 simulations. "
        "Lower standard deviation indicates "
        "greater numerical stability, not model accuracy."
    )

st.divider()

from multi_asset_dashboard import render_multi_asset

if PUBLIC_MODE:
    render_multi_asset(generate_returns, supplied_returns=returns, data_key=data_key)
else:
    render_multi_asset(generate_returns)

st.divider()

st.subheader("Model Uncertainty Quantification")

try:
    if PUBLIC_MODE:
        from uncertainty_engine import run_uncertainty
        uncertainty = public_result(
            "uncertainty quantification",
            lambda: run_uncertainty(benchmark.to_numpy()),
            "Run model uncertainty quantification",
        )
        if uncertainty is None:
            raise FileNotFoundError("Public research calculation not requested or unavailable.")
    else:
        uncertainty = pd.read_csv("uncertainty_results.csv")

    u1, u2 = st.columns(2)

    uncertainty_level = u1.selectbox(
        "Risk confidence level (%)", [95, 99], index=1, key="uncertainty_confidence"
    )

    uncertainty_metric = u2.selectbox(
        "Risk metric", ["VaR", "ES"], index=1, key="uncertainty_metric"
    )

    selected_uncertainty = uncertainty[
        (uncertainty["Confidence"] == uncertainty_level)
        & (uncertainty["Metric"] == uncertainty_metric)
    ]

    st.dataframe(selected_uncertainty.round(4), hide_index=True)

    uncertainty_base = alt.Chart(selected_uncertainty).encode(
        y=alt.Y("Model:N", title="Probability Model")
    )

    uncertainty_intervals = uncertainty_base.mark_rule(
        color="#C5A572", strokeWidth=4
    ).encode(
        x=alt.X(
            "Lower Bound ($):Q", title="Estimated Risk ($)", scale=alt.Scale(zero=False)
        ),
        x2="Upper Bound ($):Q",
    )

    uncertainty_points = uncertainty_base.mark_point(
        filled=True, color="#F5F1E8", size=120
    ).encode(
        x=alt.X("Estimate ($):Q", title="Estimated Risk ($)"),
        tooltip=[
            "Model:N",
            alt.Tooltip("Estimate ($):Q", format="$,.2f"),
            alt.Tooltip("Lower Bound ($):Q", format="$,.2f"),
            alt.Tooltip("Upper Bound ($):Q", format="$,.2f"),
        ],
    )

    st.altair_chart(
        (uncertainty_intervals + uncertainty_points).properties(height=250),
        width="stretch",
    )

    st.caption(
        (f"{benchmark_label}, $10,000, " if PUBLIC_MODE else "Benchmark: $10,000, 50% SPY / 50% QQQ, ") +
        "one trading day. "
        "Moving-block bootstrap with 20-day blocks "
        "and 1,000 resamples per risk confidence level. "
        "Approximate 95% estimation uncertainty intervals."
    )

    st.info(
        "Intervals quantify historical estimation uncertainty, "
        "not future realized losses. "
        "GARCH parameter uncertainty is not yet included."
    )

except FileNotFoundError:
    if not PUBLIC_MODE:
        st.warning("Run uncertainty_engine.py to generate results.")

st.divider()


st.subheader("Stress Window Replay & Recovery" if PUBLIC_MODE else "Historical Crisis Replay")

try:
    if PUBLIC_MODE:
        from crisis_replay import replay_authorized_returns
        replay = public_result(
            "stress window replay",
            lambda: replay_authorized_returns(returns, replay_windows(returns, synthetic)),
        )
        if replay is None:
            raise FileNotFoundError("Replay computation unavailable.")
        crisis_results, crisis_paths, public_recovery_paths = replay
        st.caption(benchmark_label + ". " + (
            "Predefined fictional stress windows, not actual historical crises." if synthetic else
            "Only windows supported by the uploaded date coverage are analyzed; otherwise sample thirds are shown."
        ))
    else:
        crisis_results = pd.read_csv("crisis_replay_results.csv")
        crisis_paths = pd.read_csv("crisis_replay_paths.csv", parse_dates=["Date"])

    crisis_display = crisis_results.rename(columns={
        "Recovery Date": "Crisis-window Recovery Date",
        "Recovery Status": "Crisis-window Recovery Status",
        "Peak-to-Recovery": "Crisis-window Peak-to-Recovery",
        "Trough-to-Recovery": "Crisis-window Trough-to-Recovery",
    })
    st.dataframe(crisis_display.round(2), hide_index=True)

    selected_crisis = st.selectbox(
        "Select replay window" if PUBLIC_MODE else "Select historical crisis", crisis_results["Crisis"].tolist()
    )

    selected_path = crisis_paths[crisis_paths["Crisis"] == selected_crisis]

    selected_result = crisis_results[crisis_results["Crisis"] == selected_crisis].iloc[
        0
    ]

    a, b = st.columns(2)

    a.metric("Final portfolio value", f"${selected_result['Final Value ($)']:,.2f}")

    b.metric("Maximum drawdown", f"{selected_result['Maximum Drawdown (%)']:.2f}%")

    recovery_columns = [
        "Underwater Days", "Time Underwater (%)",
        "Follow-up Recovery Date", "Follow-up Peak-to-Recovery",
        "Follow-up Crisis Trough-to-Recovery", "Elapsed Since Peak",
        "Follow-up Status",
    ]

    if set(recovery_columns).issubset(crisis_results.columns):
        st.subheader("Recovery Intelligence")

        def format_intervals(value):
            return "N/A" if pd.isna(value) else f"{int(value):,}"

        c, d, e = st.columns(3)
        c.metric("Underwater trading days", int(selected_result["Underwater Days"]))
        d.metric("Time underwater", f"{selected_result['Time Underwater (%)']:.2f}%")
        e.metric("Peak-to-recovery", format_intervals(selected_result["Follow-up Peak-to-Recovery"]))

        f, g = st.columns(2)
        f.metric("Crisis trough-to-recovery", format_intervals(selected_result["Follow-up Crisis Trough-to-Recovery"]))
        g.metric("Peak to recovery / last observation", format_intervals(selected_result["Elapsed Since Peak"]))

        recovery_date = selected_result["Follow-up Recovery Date"]
        st.write("Recovery date:", "N/A" if pd.isna(recovery_date) else str(recovery_date))
        st.write("Recovery status:", selected_result["Follow-up Status"])

        recovered = crisis_results.dropna(subset=["Follow-up Peak-to-Recovery"])
        if not recovered.empty:
            recovery_chart = (
                alt.Chart(recovered)
                .mark_bar(color="#C5A572")
                .encode(
                    y=alt.Y("Crisis:N", sort="-x", title=None, axis=alt.Axis(labelLimit=250)),
                    x=alt.X("Follow-up Peak-to-Recovery:Q", title="Trading intervals"),
                    tooltip=["Crisis:N", "Follow-up Peak-to-Recovery:Q", "Follow-up Recovery Date:N"],
                )
                .properties(height=180)
            )
            st.altair_chart(recovery_chart, width="stretch")

        st.caption(
            "Time underwater refers to the original crisis window. "
            "Recovery durations count trading observation intervals. "
            "The trough is the crisis-window trough, not necessarily "
            "the lowest point of the extended recovery path. "
            "The comparison excludes unrecovered episodes."
        )
    else:
        st.warning("Regenerate crisis replay CSV files to enable recovery analytics.")

    value_chart = (
        alt.Chart(selected_path)
        .mark_line(color="#C5A572", strokeWidth=3)
        .encode(
            x=alt.X("Date:T", title="Date"),
            y=alt.Y("Portfolio Value ($):Q", scale=alt.Scale(zero=False)),
            tooltip=["Date:T", alt.Tooltip("Portfolio Value ($):Q", format="$,.2f")],
        )
        .properties(height=320)
    )

    st.altair_chart(value_chart, width="stretch")

    st.subheader("Replay Drawdown" if PUBLIC_MODE else "Historical Drawdown")

    drawdown_chart = (
        alt.Chart(selected_path)
        .mark_area(color="#B85C65", opacity=0.65)
        .encode(
            x=alt.X("Date:T", title="Date"),
            y=alt.Y("Drawdown (%):Q", title="Drawdown (%)"),
            tooltip=["Date:T", alt.Tooltip("Drawdown (%):Q", format=".2f")],
        )
        .properties(height=250)
        .interactive()
    )

    st.altair_chart(drawdown_chart, width="stretch")

    st.subheader("Extended Recovery Trajectory")
    try:
        full_recovery = public_recovery_paths if PUBLIC_MODE else pd.read_csv("crisis_recovery_paths.csv", parse_dates=["Date"])
        episode_path = full_recovery[full_recovery["Crisis"] == selected_crisis]
        if episode_path.empty:
            st.info("No drawdown episode to display for this crisis.")
        else:
            episode_path = episode_path.sort_values("Date")
            base = alt.Chart(episode_path).encode(x=alt.X("Date:T", title="Date"))
            trajectory = base.mark_line(color="#C5A572", strokeWidth=3).encode(
                y=alt.Y("Portfolio Value ($):Q", title="Portfolio value ($)", scale=alt.Scale(zero=False)),
                tooltip=["Date:T", "Phase:N", alt.Tooltip("Portfolio Value ($):Q", format="$,.2f"),
                         alt.Tooltip("Return from Episode Peak (%):Q", format=".2f")],
            )
            peak_line = base.mark_line(color="#94A3B8", strokeDash=[6, 4]).encode(
                y=alt.Y("Episode Peak ($):Q", title="Portfolio value ($)", scale=alt.Scale(zero=False))
            )
            layers = trajectory + peak_line
            if (episode_path["Phase"] == "Post-crisis").any():
                cutoff = pd.DataFrame({"Date": [selected_path["Date"].max()]})
                cutoff_rule = alt.Chart(cutoff).mark_rule(color="#B85C65", strokeDash=[4, 4]).encode(x="Date:T")
                layers = layers + cutoff_rule
            st.altair_chart(layers.properties(height=320).interactive(), width="stretch")
            st.caption("Gold: portfolio trajectory. Grey dashed: original episode peak. "
                       "Red dashed: crisis cutoff, when the recovery extends beyond it. "
                       "The path ends at recovery or the last available observation; "
                       "original crisis metrics are unchanged.")
    except FileNotFoundError:
        st.warning("Run crisis_replay.py to generate extended recovery trajectories.")

    st.caption(
        (f"{benchmark_label}, $10,000. Daily rebalancing using the current return source. "
         "Trading costs excluded; replay windows differ in duration." if PUBLIC_MODE else
         "Historical benchmark: $10,000, 50% SPY / 50% QQQ. "
         "Daily rebalancing with adjusted prices. Trading costs excluded. "
         "Historical crisis periods differ in duration.")
    )

    st.info(
        ("Replay illustrates cumulative returns and drawdown within the selected data windows. "
         "Fictional windows are not historical crises; replay cannot predict future losses." if PUBLIC_MODE else
         "Historical replay illustrates realized portfolio exposure during past crises. "
         "It does not predict future crisis losses.")
    )

except FileNotFoundError:
    if not PUBLIC_MODE:
        st.warning("Run crisis_replay.py to generate results.")

st.divider()


st.subheader("Correlation Stress Test")

asset_returns = returns[[asset_a, asset_b]]

asset_means = asset_returns.mean().to_numpy()
asset_vols = asset_returns.std().to_numpy()

observed_corr = asset_returns.corr().iloc[0, 1]

portfolio_mean = weights @ asset_means

stress_rng = np.random.default_rng(42)
shocks = stress_rng.standard_normal(shape)

stress_results = []

scenarios = [
    ("Uncorrelated", 0.0),
    ("Moderate correlation", 0.5),
    ("Calibration correlation" if PUBLIC_MODE else "Historical correlation", observed_corr),
    ("Perfect correlation", 1.0),
]

for scenario, rho in scenarios:
    covariance = np.array(
        [
            [asset_vols[0] ** 2, rho * asset_vols[0] * asset_vols[1]],
            [rho * asset_vols[0] * asset_vols[1], asset_vols[1] ** 2],
        ]
    )

    portfolio_vol = np.sqrt(max(0, weights @ covariance @ weights))

    stress_returns = portfolio_mean + portfolio_vol * shocks

    if np.any(stress_returns <= -1):
        st.error("Invalid simulated return.")
        st.stop()

    stress_values = capital * np.prod(1 + stress_returns, axis=1)

    stress_risk = calculate_risk(capital, stress_values, confidence)

    stress_results.append(
        {
            "Scenario": scenario,
            "Correlation": rho,
            "VaR ($)": stress_risk["value_at_risk"],
            "Expected Shortfall ($)": stress_risk["expected_shortfall"],
            "Probability of Loss (%)": stress_risk["probability_of_loss"],
        }
    )

stress_df = pd.DataFrame(stress_results)

st.dataframe(stress_df.round(2), hide_index=True)

st.bar_chart(
    stress_df.set_index("Scenario")[["VaR ($)", "Expected Shortfall ($)"]], stack=False
)

st.caption(
    "Normal-model stress test with constant "
    "asset returns and volatility assumptions. "
    "Only asset correlation changes."
)
st.divider()
st.subheader("Export Quantitative Risk Audit")

report = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Axiom Quantitative Risk Audit</title>

<style>
body {{
    font-family: Arial, sans-serif;
    background: #FAF8F3;
    color: #101827;
    max-width: 1100px;
    margin: 40px auto;
    padding: 30px;
    line-height: 1.6;
}}

h1 {{
    font-size: 36px;
    letter-spacing: 2px;
}}

h2 {{
    border-bottom: 2px solid #C5A572;
    padding-bottom: 8px;
    margin-top: 35px;
}}

table {{
    border-collapse: collapse;
    width: 100%;
    font-size: 13px;
}}

th {{
    background: #101827;
    color: #F5F1E8;
    padding: 12px;
}}

td {{
    padding: 10px;
    border-bottom: 1px solid #D5D5D5;
}}

.brand {{
    color: #987744;
    letter-spacing: 5px;
}}

.footer {{
    margin-top: 40px;
    color: #64748B;
    font-size: 12px;
}}

@media print {{
    body {{
        margin: 0;
        padding: 15px;
    }}
    tr {{
        break-inside: avoid;
    }}
}}
</style>
</head>

<body>

<p class="brand">AXIOM / RESEARCH EDITION</p>

<h1>Quantitative Risk Audit</h1>

<p>Portfolio Risk Intelligence | Version 0.4.0</p>
<p>Data source: {source_label}</p>

<h2>01. Portfolio Configuration</h2>

<p>Initial capital: ${capital:,.2f}</p>
<p>{asset_a} allocation: {spy_weight}%</p>
<p>{asset_b} allocation: {qqq_weight}%</p>
<p>Investment horizon: {days} trading days</p>
<p>Confidence level: {confidence}%</p>
<p>Selected model: {model}</p>
<p>Simulation count per model: {shape[0]:,}</p>
<p>Random seed: 42</p>

<h2>02. Quantitative Risk Assessment</h2>

<p>Average final value:
${risk["average_value"]:,.2f}</p>

<p>Median final value:
${risk["median_value"]:,.2f}</p>

<p>Probability of loss:
{risk["probability_of_loss"]:.2f}%</p>

<p>Value at Risk:
${risk["value_at_risk"]:,.2f}</p>

<p>Expected Shortfall:
${risk["expected_shortfall"]:,.2f}</p>

<h2>03. Comparative Model Audit</h2>

{comparison_df.round(2).to_html(index=False)}

<p>Model disagreement measures sensitivity
to modelling assumptions. It does not establish
which model is correct.</p>

<h2>04. Statistical Model Validation</h2>

{pd.DataFrame(validation).to_html(index=False)}

<p>{observations:,} out-of-sample observations.
252-day rolling estimation window.
One-day VaR coverage tested at 5%
statistical significance using the Kupiec test.</p>

<h2>05. Correlation Stress Analysis</h2>

{stress_df.round(4).to_html(index=False)}

<p>Calibration correlation: {observed_corr:.4f}</p>

<p>Stress scenarios use the normal model
with fixed expected returns and volatility.
Only correlation changes.</p>

<h2>06. Methodology and Limitations</h2>

<p>{source_label}.</p>

<p>Calibration return observations:
{len(historical):,}</p>

<p>Sample period:
{returns.index.min():%Y-%m-%d}
to {returns.index.max():%Y-%m-%d}</p>

<p>Constant-volatility models assume independent daily returns; GARCH allows conditional volatility. Simulations assume daily rebalancing and no transaction costs.</p>

<p>Historical performance does not guarantee
future results. Simulation estimates are
subject to sampling uncertainty and model risk.</p>

<p>The Kupiec test evaluates one-day VaR
coverage frequency. It does not validate
Expected Shortfall or longer-horizon forecasts.</p>

<p class="footer">
AXIOM RISK AUDITOR |
Educational research prototype |
Not investment advice
</p>

</body>
</html>
"""

st.download_button(
    label="Download Quantitative Risk Audit",
    data=report.encode("utf-8"),
    file_name="Axiom_Risk_Audit.html",
    mime="text/html",
    on_click="ignore",
)

if not PUBLIC_MODE and st.button("Save Report to Workspace"):
    from pathlib import Path

    export_folder = Path("exports_private")
    export_folder.mkdir(exist_ok=True)

    export_path = export_folder / "Axiom_Risk_Audit.html"

    export_path.write_text(report, encoding="utf-8")

    st.success(f"Report saved: {export_path}")
st.caption("Export a complete report based on your current portfolio configuration.")
