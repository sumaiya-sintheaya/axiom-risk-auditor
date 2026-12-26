# AXIOM recorded dashboard walkthrough

[Watch the silent demo](../assets/demo/axiom-demo.mp4) · [Media specifications and verification status](../assets/demo/README.md)

Edited from the owner-supplied Streamlit recording and authentic dashboard screenshots on 26 December 2026. Live input sequences are retained at original speed; chart scrolling, hovering and zooming are genuine recorded application interactions played at 79–89% of original speed for readability. Selected analytical proof views use gently eased framing over actual captures, joined with 0.4-second dissolves. All numerical output is from fictional demonstration data.

| Approximate time | Dashboard view | Caption |
|---|---|---|
| 0:00–0:05 | AXIOM RISK AUDITOR | Interactive quantitative risk research  —  Full simulation engine, using fictional returns. |
| 0:05–0:09 | Portfolio risk overview | 5,000 scenarios estimate the distribution, probability of loss, VaR and expected shortfall. |
| 0:09–0:13 | Compare five risk models | Normal, bootstrap, Student-t, GARCH and GARCH Student-t. Model disagreement reveals assumption sensitivity. |
| 0:13–0:27 | Explore a different risk scenario | Change the horizon, allocation, confidence and model; the projected distribution and risk estimates update live. |
| 0:27–0:32 | Out-of-sample statistical validation | 252-day rolling estimation; 504 one-day forecasts. Exact coverage and likelihood tests may disagree. |
| 0:32–0:37 | Monte Carlo convergence diagnostics | From 5,000 to 100,000 simulations, across-run variability declines in this benchmark. |
| 0:37–0:40 | Numerical convergence | Lower across-run variability indicates numerical stability, not model accuracy. |
| 0:40–0:48 | Custom multi-asset risk audit | Select assets and weights, capital, horizon and confidence level; submit to calculate portfolio risk. |
| 0:48–0:53 | Model uncertainty quantification | Explore the 99% expected-shortfall estimates and approximate 95% estimation uncertainty intervals. |
| 0:53–1:00 | Fictional stress-window replay | Track maximum drawdown, underwater trading days and peak-to-recovery intervals. |
| 1:00–1:13 | Interactive drawdown and recovery | Hover and zoom through the fictional drawdown and recovery paths. Recovery is not guaranteed. |
| 1:13–1:18 | Correlation stress test | Hold returns and volatility assumptions fixed; compare risk as asset correlation changes. |
| 1:18–1:21 | Export a quantitative risk audit | Download an HTML report with configuration, model estimates and methodological limitations. |
| 1:21–1:25 | Explore the interactive research prototype | axiom-risk-auditor.streamlit.app  —  Fictional demonstration; not investment advice. |

The file is silent and contains burned-in captions. Public playback and direct download remain to be checked after merge. The video is a walkthrough, not independent statistical validation or a claim of real-world financial performance.
