![AXIOM Risk Auditor](AXIOM_Social_Preview.jpg)
# Axiom Risk Auditor
[![AXIOM Automated Tests](https://github.com/sumaiya-sintheaya/axiom-risk-auditor/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/sumaiya-sintheaya/axiom-risk-auditor/actions/workflows/tests.yml)
![Statement coverage snapshot](coverage-badge.svg)

**Creator, Project Owner & Lead Developer:** Sheikh Sumaiya Sintheaya

**Copyright © 2026 Sheikh Sumaiya Sintheaya.**

See [COPYRIGHT.md](COPYRIGHT.md) for rights and permissions.


**v0.4.0 — educational quantitative finance research prototype**

Axiom compares portfolio risk forecasts across distributional assumptions and dynamic volatility models. Its Streamlit interface supports portfolio configuration, simulated terminal-value distributions, comparative tail-risk metrics, statistical backtesting, convergence diagnostics, uncertainty intervals, historical crisis replay, correlation stress testing and custom long-only multi-asset portfolios.

## Research Publications

### Research Note 01 — Can a risk model pass a VaR backtest and still miss clustered losses?

An investigation into the limitations of unconditional coverage testing through controlled synthetic experiments comparing Kupiec and Christoffersen statistical backtests.

The study examines how the temporal concentration of VaR exceptions affects statistical test outcomes while holding the overall exception frequency constant.

**Research materials:** Mathematical derivations, reproducible Python experiments, synthetic datasets, statistical results and visualizations.

[Read the research note](research/01-var-clustering/) · [Reproduce the experiment](research/01-var-clustering/experiment.py) · [Join the discussion](https://github.com/sumaiya-sintheaya/axiom-risk-auditor/discussions/4)

---
## Models and methodology

- Normal Monte Carlo and empirical historical bootstrap.
- Student-t Monte Carlo with five degrees of freedom and variance-standardized innovations.
- GARCH(1,1) with Gaussian innovations and GARCH(1,1) with fitted Student-t innovations.
- Value at Risk (VaR), Expected Shortfall (ES), and simulated probability of loss, using daily rebalancing and no trading costs.
- Benchmark: 50% SPY / 50% QQQ, adjusted historical prices for 2021–2025; 1,254 daily returns. Rolling one-day VaR evaluation uses a 252-day estimation window and 1,002 subsequent forecasts per model and risk confidence level (95% and 99%).
- Kupiec unconditional coverage and Christoffersen independence and conditional coverage likelihood-ratio tests; significance level 5%. The displayed verdict refers only to Kupiec coverage.
- Convergence diagnostics: four models, 5,000 / 20,000 / 100,000 simulations, ten random seeds per configuration. Across-run standard deviation measures numerical stability, not forecast accuracy.
- Moving-block bootstrap uncertainty: three constant-volatility models, 20-day blocks, 1,000 resamples per risk level. GARCH parameter uncertainty is not included.

## Benchmark evaluation

The original research benchmark compared five models using rolling one-day forecasts. This public source edition omits archived numerical results pending data redistribution review. The scripts below regenerate outputs locally using data the reader is authorized to use. Non-rejection of a statistical test does not establish model validity, and VaR coverage tests do not validate Expected Shortfall.

## Run locally

Use Python 3.11.14 (the recorded development version). From the repository root on macOS/Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-freeze.txt
python -m pip install matplotlib
export AXIOM_ALLOW_LIVE_DATA=1
python convergence_engine.py
python advanced_backtest.py
python uncertainty_engine.py
python crisis_replay.py
python -m streamlit run dashboard.py
```

The frozen requirements are generated from the validated dependency lock file. Installation and all 238 automated tests were verified in a fresh Python 3.11.18 environment.

The dashboard requires historical market data. The explicit environment variable permits a fresh retrieval via yfinance if the private benchmark snapshot is absent. Fresh data can differ from the archived benchmark. Respect the data provider's terms and any applicable redistribution restrictions. The custom multi-asset and crisis replay engines retrieve their own historical data.

Run the result-generation scripts before launching the dashboard: the convergence display requires its CSV. The public edition contains no archived CSV outputs. The fresh-download path is optional and should only be used if authorized by the provider. The commands have not been verified in a clean runtime.

## Tests

```bash
uv run --locked --with coverage coverage run -m pytest -v
uv run --locked --with coverage coverage report --show-missing
uv run --locked --with coverage coverage json -o coverage.json
uv run --locked --with coverage python .github/scripts/coverage_badge.py coverage.json coverage-badge.svg
```

The SVG is a static statement-coverage snapshot generated from `coverage.json`; the read-only Actions workflow does not update it. Regenerate it with the final command above after running the tests. Unit tests are not evidence of financial model validity.

## Repository layout

| File | Purpose |
|---|---|
| `dashboard.py` | Main Streamlit interface and HTML export |
| `market_data.py` | Benchmark download, private snapshot and integrity checks |
| `garch_engine.py`, `garch_simulation.py`, `garch_student_engine.py` | Conditional volatility estimation and simulation |
| `risk_metrics.py` | Portfolio risk metrics |
| `advanced_backtest.py` | Rolling VaR backtests and statistical tests |
| `convergence_engine.py` | Repeated-seed numerical stability diagnostics |
| `uncertainty_engine.py` | Moving-block bootstrap intervals |
| `crisis_replay.py` | Historical portfolio replay and drawdown |
| `multi_asset_engine.py`, `multi_asset_dashboard.py` | Custom portfolio construction and audit |
| `test_*.py` | Automated tests |

## Reproducibility and limitations

The private master backup contains the original frozen 2021–2025 benchmark prices, returns, retrieval metadata and SHA-256 checksums. The two dataset hashes were independently verified during packaging. The raw dataset, all archived benchmark CSV outputs, private report and development-environment-specific account/workflow configuration are intentionally excluded from this public source bundle. The original benchmark is preserved; the browser export may redirect to hosting-platform authentication, although saving to the workspace was verified by the existence of a generated HTML report. That report contains the earlier two-model validation section and a general independence assumption that does not describe the GARCH models accurately. Treat the dashboard's advanced validation table as the fuller result. The HTML export does not contain every dashboard module.

Axiom is an educational prototype, not a trading system, investment recommendation or production risk platform. Model calibration, regime sensitivity, transaction costs, data availability, numerical tail sampling and out-of-sample performance limit its conclusions.

## Development disclosure

Developed as a student research and software portfolio project with AI-assisted coding, debugging, and documentation. Review and understand the implementation before presenting it or making independent authorship claims. No open-source license is assigned; public visibility does not grant unrestricted reuse rights.


## v0.4.0 development progress

- Rolling VaR and ES forecasting.
- Exact coverage and HAC calibration diagnostics.
- Quantile and FZ0 forecast scoring.
- Paired HAC tests with Holm-adjusted p-values.
- Integrated forecast performance dashboard.

FZ0 requires ES >= VaR > 0.
Rankings are descriptive; inference is asymptotic.

Methodology: Patton, Ziegel and Chen (2019),
Journal of Econometrics.

Verified December 23, 2026:
157 automated tests passed during Session 5.
Full dashboard smoke test passed.
Private benchmark data remain excluded from GitHub.


## Market Regime and Volatility Diagnostics

AXIOM includes causal historical volatility regime
classification and regime-specific forecast evaluation.

Capabilities:

- Rolling 20-day annualized volatility.
- Adaptive 126-day historical calibration thresholds.
- Low, normal and high volatility classifications.
- Strict prevention of look-ahead bias.
- Regime-specific VaR coverage and forecast scoring.
- GARCH convergence and sparse-sample warnings.
- Return, squared-return and absolute-return autocorrelation.
- Ljung-Box diagnostics with Holm multiple-testing correction.
- Historical date and realized-loss alignment verification.
- Integrated Market regimes dashboard tab.

Historical benchmark findings:

The preserved 50/50 SPY-QQQ benchmark contains 1,254
historical observations and 1,002 forecast observations
per model and confidence level.

The forecast sample contains 422 low-volatility,
228 normal-volatility and 352 high-volatility observations.

At 99% confidence, observed high-volatility VaR breach
rates include:

- Normal: 6.5341%.
- Historical: 5.3977%.
- Student-t: 4.2614%.
- GARCH Student-t: 1.9886%.

The nominal expected breach rate is 1%.

Squared and absolute returns exhibit statistically
significant serial dependence at diagnostic lags of
5, 10 and 20 after Holm correction.

These findings are sample-specific. Regime-specific
comparisons are descriptive and do not establish
statistical superiority. Volatility dependence does
not establish the validity of a particular GARCH model.

Historical regime analysis requires the aligned
benchmark snapshot and forecast records. Private
historical data is not included in the public repository.

Validation milestone: 204 automated tests passed,
including historical alignment and look-ahead bias tests.

### Market Regime Sensitivity and Ranking Robustness

AXIOM evaluates the sensitivity of regime-specific risk
forecasts across nine predefined configurations:

- Volatility windows: 10, 20 and 40 trading days.
- Calibration windows: 63, 126 and 252 trading days.
- Common evaluation sample: 962 trading observations.
- Regime assignments: 8,658.
- Sensitivity result records: 270.
- Model ranking records: 540.

All configurations use an identical evaluation period
to reduce sample-selection effects.

#### Historical Benchmark Findings

At 99% confidence during high-volatility conditions,
GARCH Student-t achieved:

- First place under quantile scoring in all nine configurations.
- First place under joint FZ0 scoring in all nine configurations.
- Observed VaR breach rates between 0.9464% and 1.9231%.
- Mean absolute coverage gap of 0.3673 percentage points.

Gaussian GARCH consistently ranked second under both
scoring methods.

These findings demonstrate descriptive robustness across
the tested regime definitions, not statistical superiority
or guaranteed future performance.

#### Research Reproducibility

The research manifest records SHA-256 input fingerprints,
experiment parameters, portfolio weights, software
versions and methodological limitations.

Private historical market data is not embedded in the
manifest.

#### Validation and Limitations

- Rankings require complete, eligible model comparisons.
- Tied first-place rankings receive fractional credit.
- Unreliable fits are excluded from relevant comparisons.
- Configurations share historical observations and are
  not independent experiments.
- Sensitivity analysis changes regime definitions without
  refitting the underlying forecasting models.
- Independent reproduction requires access to the
  historical benchmark and forecast records.

Session 7 validation: 238 automated tests passed.
All six statistical validation dashboard tabs verified.
Original dashboard identity preserved.
