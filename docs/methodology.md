# Methodology

## Risk convention

For an initial portfolio value \(V_0\) and terminal value \(V_T\), loss is \(L=V_0-V_T\). Positive loss is adverse. Simple returns are expressed as decimals; an output risk percentage in this documentation is 100 times its decimal value. The confidence level argument to the risk functions is on a 0–100 scale. The tail probability is \(\alpha=1-c/100\).

- VaR: upper loss quantile. The [empirical engine](../risk_metrics.py) uses linear sample-percentile interpolation.
- Expected Shortfall: empirical mean of exactly the worst \(\alpha\) fraction of losses, fractionally weighting the boundary observation where necessary. This is not simply the average of values above the interpolated percentile.
- Probability of loss: fraction of terminal values strictly below initial value, multiplied by 100.
- Drawdown: reduction relative to the running peak; see [recovery implementation](../crisis_replay.py).

## Forecast models

| Model | Assumption |
|---|---|
| Gaussian | Independent normal innovations under a constant mean/volatility in simulation |
| Historical bootstrap | Resampling observed returns with replacement |
| Student-t | Five degrees of freedom for constant-volatility comparison; scale is volatility times sqrt((df−2)/df), df > 2 |
| Gaussian GARCH(1,1) | Conditional variance follows a fitted GARCH recursion with Gaussian innovations |
| Student-t GARCH(1,1) | Conditional variance with fitted heavy-tailed innovations |

The [analytical tail-risk experiment](../research/02-tail-assumptions/) holds mean and variance fixed to isolate distribution shape. It is not a fitted historical model.

## Backtesting

[Rolling forecasts](../advanced_backtest.py) use the preceding 252 returns by default and predict one day ahead. Actual loss is minus the next return. Breaches use strictly greater-than VaR. Kupiec measures unconditional coverage; Christoffersen examines first-order independence and joint coverage. Exact binomial coverage is under IID breach assumptions. Missing transition rows may make Christoffersen unavailable. ES calibration is separately evaluated. The code marks nonconverged fits as unreliable.

[Quantile and FZ0 scores](../forecast_scoring.py) compare aligned forecasts; FZ0 requires ES >= VaR > 0. [HAC and Holm](../forecast_comparison.py) address dependence and multiple comparisons, respectively. Inference remains assumption-dependent.

## Regime and numerical sensitivity

The [classification algorithm](../market_regimes.py) uses shifted rolling daily volatility and prior quantile thresholds, default 20 / 126 observations; sensitivity changes windows. [Convergence](../convergence_engine.py) concerns repeated-seed simulation variability, not forecast accuracy. [Uncertainty](../uncertainty_engine.py) uses moving-block bootstrap for constant-volatility models; it excludes GARCH parameter uncertainty.

See [research notes](../research/) for public experiment-specific assumptions and references.
