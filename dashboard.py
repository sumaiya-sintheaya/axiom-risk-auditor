import streamlit as st
import numpy as np
import pandas as pd


from risk_metrics import calculate_risk

st.set_page_config(page_title="Axiom Risk Auditor", page_icon="📊", layout="wide")

st.title("AXIOM RISK AUDITOR")
st.caption("Quantitative Financial Risk Intelligence | v0.4.0")


@st.cache_data
def load_returns():
    from market_data import returns

    return returns.copy()


# User controls

st.sidebar.header("Portfolio Configuration")

capital = st.sidebar.number_input(
    "Initial investment ($)", min_value=100, max_value=10000000, value=10000
)

spy_weight = st.sidebar.slider("SPY allocation (%)", 0, 100, 50)

qqq_weight = 100 - spy_weight

st.sidebar.write(f"QQQ allocation: {qqq_weight}%")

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

try:
    returns = load_returns()
except Exception as error:
    st.error(f"Market data unavailable: {error}")
    st.stop()

weights = np.array([spy_weight / 100, qqq_weight / 100])

historical = returns[["SPY", "QQQ"]].to_numpy() @ weights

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


simulated = generate_returns(model, historical, shape)
if np.any(simulated <= -1):
    st.error("Invalid simulated return detected.")
    st.stop()

final_values = capital * np.prod(1 + simulated, axis=1)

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


st.subheader("Historical Asset Correlation")
st.dataframe(returns.corr().round(4))

st.caption(
    "5,000 simulated scenarios. "
    "Historical calibration: 2021–2025. "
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
    samples = generate_returns(model_name, historical, shape)

    if np.any(samples <= -1):
        st.error("Invalid simulated return detected.")
        st.stop()

    outcomes = capital * np.prod(1 + samples, axis=1)

    result = calculate_risk(capital, outcomes, confidence)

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

if normal_es > 0:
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

convergence = pd.read_csv("convergence_results.csv")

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

render_multi_asset(generate_returns)

st.divider()

st.subheader("Model Uncertainty Quantification")

try:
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
        "Benchmark: $10,000, 50% SPY / 50% QQQ, "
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
    st.warning("Run uncertainty_engine.py to generate results.")

st.divider()


st.subheader("Historical Crisis Replay")

try:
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
        "Select historical crisis", crisis_results["Crisis"].tolist()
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

    st.subheader("Historical Drawdown")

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
        full_recovery = pd.read_csv("crisis_recovery_paths.csv", parse_dates=["Date"])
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
        "Historical benchmark: $10,000, "
        "50% SPY / 50% QQQ. "
        "Daily rebalancing with adjusted prices. "
        "Trading costs excluded. "
        "Historical crisis periods differ in duration."
    )

    st.info(
        "Historical replay illustrates realized "
        "portfolio exposure during past crises. "
        "It does not predict future crisis losses."
    )

except FileNotFoundError:
    st.warning("Run crisis_replay.py to generate results.")

st.divider()


st.subheader("Correlation Stress Test")

asset_returns = returns[["SPY", "QQQ"]]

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
    ("Historical correlation", observed_corr),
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

<p>Portfolio Risk Intelligence | Version 0.3.0</p>

<h2>01. Portfolio Configuration</h2>

<p>Initial capital: ${capital:,.2f}</p>
<p>SPY allocation: {spy_weight}%</p>
<p>QQQ allocation: {qqq_weight}%</p>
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

<p>Historical correlation: {observed_corr:.4f}</p>

<p>Stress scenarios use the normal model
with fixed expected returns and volatility.
Only correlation changes.</p>

<h2>06. Methodology and Limitations</h2>

<p>Historical data source: Yahoo Finance,
retrieved through yfinance.</p>

<p>Historical return observations:
{len(historical):,}</p>

<p>Sample period:
{returns.index.min():%Y-%m-%d}
to {returns.index.max():%Y-%m-%d}</p>

<p>The simulations assume independent daily
returns, daily portfolio rebalancing and
no transaction costs.</p>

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

if st.button("Save Report to Workspace"):
    from pathlib import Path

    export_folder = Path("exports_private")
    export_folder.mkdir(exist_ok=True)

    export_path = export_folder / "Axiom_Risk_Audit.html"

    export_path.write_text(report, encoding="utf-8")

    st.success(f"Report saved: {export_path}")
st.caption("Export a complete report based on your current portfolio configuration.")
