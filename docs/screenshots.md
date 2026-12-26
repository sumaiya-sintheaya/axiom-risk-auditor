# Live dashboard screenshot gallery

Captured by the project owner on 26 December 2026 from the public AXIOM v0.4.0 source-edition dashboard following the publication-polish merge ([PR #7](https://github.com/sumaiya-sintheaya/axiom-risk-auditor/pull/7)). These are actual interface screenshots, not design mockups. The images are preserved as captured; scrollable tables may show only their visible portion.

**[Open the interactive dashboard](https://axiom-risk-auditor.streamlit.app/)** · [Data sources and verification scope](public-deployment.md) · [Methodology](methodology.md)

All displayed outcomes use the fictional demonstration dataset, not real-market returns, performance estimates or investment recommendations.

## Portfolio risk and simulated outcomes

Default illustration: $10,000 beginning capital; 50/50 DEMO_A and DEMO_B; 252 trading observations; Normal Monte Carlo; 95% risk confidence; 5,000 simulated outcomes.

![Portfolio overview showing simulated mean final value, loss probability, VaR, expected shortfall and histogram](../assets/screenshots/portfolio-risk-overview.webp)

## Comparative risk audit

Five model specifications compare VaR, expected shortfall and loss probability under the same portfolio settings. Differences describe model sensitivity, not which forecast is correct.

![Comparative audit of normal, historical bootstrap, Student-t, GARCH and GARCH Student-t models](../assets/screenshots/comparative-risk-audit.webp)

## Rolling VaR validation

A fixed 50/50 fictional benchmark, 252-observation estimation window and 504 out-of-sample one-day forecasts. The table illustrates both 95% and 99% VaR coverage; the visible verdicts can differ across tests. Non-rejection is not evidence that a model is true.

![Advanced statistical validation showing rolling VaR tests and tabs for other diagnostics](../assets/screenshots/advanced-var-validation.webp)

## Monte Carlo convergence

Across-run VaR and ES variability at 5,000, 20,000 and 100,000 draws. The line chart shows reduced VaR sampling variability for this demonstration; convergence does not establish forecast accuracy.

![Convergence summary table for one-day 99 percent risk](../assets/screenshots/convergence-table.webp)

![Across-run standard deviation of VaR against simulation count for four models](../assets/screenshots/convergence-chart.webp)

## Model uncertainty

Approximate 95% estimation uncertainty intervals for one-day 99% expected shortfall using moving-block bootstrap, with 20-observation blocks and 1,000 resamples. These intervals are not predictions of realized future loss.

![Expected shortfall estimation uncertainty for normal, historical and Student-t models](../assets/screenshots/model-uncertainty.webp)

## Fictional stress-window replay

Illustrative drawdowns and portfolio recovery metrics for predefined fictional windows. These are not actual historical crises.

![Fictional stress windows showing capital, returns, maximum drawdown, time underwater and selected replay](../assets/screenshots/stress-replay.webp)
