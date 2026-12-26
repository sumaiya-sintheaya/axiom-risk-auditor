# AXIOM synthetic risk explorer

Open [index.html](index.html) as a downloaded local file in a modern browser, or serve this directory using a local static server. The HTML is standalone and embeds the scenario data and project artwork. It makes no external requests; no Python runtime or Streamlit installation is required simply to open it.

**Purpose:** a recruiter-facing offline demonstration of selected AXIOM risk-engine capabilities. It is not the original Streamlit dashboard, an empirical market dataset, or a replacement for the five-model AXIOM framework.

## How it works

- 600 seeded observations from two **fictional** asset return series; one deliberately higher-volatility period.
- Five predefined long-only portfolio weights, 1/21/63-day simulation horizons, 95/99% confidence and three models. 90 scenario combinations, 5,000 paths per model; capital scales dollar outputs linearly.
- The Python generator invokes AXIOM's existing `model_comparison.simulate_models`, `risk_metrics.calculate_risk` and `backtest.run_basic_backtest`. A synthetic historical bootstrap resamples the fictional portfolio history. Drawdown is the realized synthetic path relative to its running peak, including the initial baseline.
- The basic rolling backtest compares one-day Gaussian and historical quantile forecasts on 348 held-out observations after the initial 252-observation calibration window. It reports Kupiec unconditional coverage only. It does not fit GARCH, test independence, validate ES or reproduce private research.
- Same histogram bin edges for all three models in each weight/horizon configuration. Browser interaction selects precomputed model/portfolio output, not live fitting or market-data retrieval.

## Rebuild and verify

From the repository root in an environment with Python, NumPy and pandas:
```bash
python -m examples.synthetic_explorer
python -m unittest -v test_synthetic_explorer
node public-demo/test-interface.mjs
```

Python 3.12.16, NumPy 2.3.5 and pandas 2.2.3 were used. Seed 90417, 600 observations, 5,000 simulations, five weights and three horizons. Scenario JSON SHA-256: `cf0798331ee7e74179fd4058f5897729afa49c54aa4174ca9973db823a488418`. The generation is deterministic in the reviewed environment; equivalent environments should compare numeric results using the test tolerances, not insist on identical serialized metadata.

Verified: seven new Python tests passed, and Node executed the shipped JS with a minimal DOM adapter across all 90 scenarios, capital scaling, invalid input and reset. Parsed HTML has unique IDs, associated labels and no external resource tags. **A real browser smoke test, visual/mobile/accessibility review, public hosting and video recording are pending.** The local Chromium executable was unavailable, and the cloud browser cannot open local files. Do not report actual display or public availability as verified.

For public deployment, serve the static HTML as a real web page (not just a GitHub file-source view), verify a signed-out visit, then update the README link with the confirmed URL. Do not substitute this for the original Streamlit app link: label it "Synthetic risk explorer".
