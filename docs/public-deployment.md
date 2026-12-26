# Full public Streamlit deployment

The public-mode dashboard uses the existing AXIOM v0.4.0 Streamlit application and numerical engines. It is **not** the separate static HTML explorer.

## Data-access boundary

The private/local workflow is unchanged by default. Public mode uses either:
- A repeatable four-asset fictional demonstration dataset (756 business-indexed observations, seed 90417; deliberately constructed stress periods; not market history). Dates are only a fictional observation index.
- A visitor-supplied, authorized UTF-8 CSV of aligned daily **decimal returns**. The first column must be `Date` (`YYYY-MM-DD`), then 2–8 distinct asset names. Supply 350–6,000 complete, chronologically sorted observations (maximum 2 MB); `0.01` means 1%. No data-provider download is initiated in public mode. The visitor must have permission to upload the dataset for hosted processing and should not upload confidential data. AXIOM does not save these uploads or results into repository files or a shared data cache.

For example, the first two rows of a valid-format file might look like:
```csv
Date,ASSET_A,ASSET_B,ASSET_C
2025-01-02,0.004,-0.002,0.001
2025-01-03,-0.006,0.007,0.002
```
A complete upload needs at least 350 observations, not merely these two example rows.

## Deploy

Deploy `dashboard.py` from `main` using Python 3.11 and the locked project dependencies. In Streamlit's hosted **Secrets** settings, enter the following root-level configuration (a feature flag, not a credential):
```toml
AXIOM_PUBLIC_MODE = "1"
```
Do **not** enable `AXIOM_ALLOW_LIVE_DATA` for public hosting, add a private snapshot, or commit secrets. Reboot the app after configuration if it does not rerun.

To run locally with the same lock:
```bash
uv sync --locked
AXIOM_PUBLIC_MODE=1 uv run --locked streamlit run dashboard.py
```

## Numerical scope and verification

The original Monte Carlo, bootstrap, Student-t, Gaussian GARCH and Student-t GARCH engines, VaR/ES risk measures, comparative risk audit, correlation stress test, multi-asset form, convergence, uncertainty, rolling backtesting, recovery, forecast scoring, regimes and rank/sensitivity diagnostics are retained. The first two assets are the baseline portfolio; fixed-reference calculations use a 50/50 benchmark. The public multi-asset form accepts only assets present in the chosen data source. Expensive rolling GARCH backtesting, convergence and bootstrap uncertainty calculations run on demand. The rolling advanced suite uses at most the latest 756 observations (252-day estimation window) and flags nonconverged finite GARCH fits as unreliable; the strict private-mode fit behavior is retained.

Fictional replay windows are labelled fictional. Uploaded datasets use named historical date windows only where the uploaded date range covers them; otherwise, explicitly labelled chronological sample windows are used. Uploaded historical observations are not independently authenticated.

No precomputed static explorer outputs or private generated CSVs are read by the public-mode dashboard. Public report exports download to the visitor's browser rather than writing into the server workspace.

## Deployment verification — 26 December 2026

- [PR #6](https://github.com/sumaiya-sintheaya/axiom-risk-auditor/pull/6): [CI passed](https://github.com/sumaiya-sintheaya/axiom-risk-auditor/actions/runs/51919750531) with 84.2% statement coverage on that run.
- [Public dashboard](https://axiom-risk-auditor.streamlit.app/): project owner confirmed successful access in an incognito window.
- Default fictional source: visible risk overview, five-model comparison, basic validation, advanced VaR coverage (504 rolling forecasts), convergence, multi-asset audit, uncertainty and stress/recovery diagnostics. With $10,000, 50/50 DEMO_A/DEMO_B, 252 trading days and 95% confidence, the displayed normal-model VaR was $1,600.24, ES $2,160.30 and probability of loss 25.26%. These are illustrative, not market-risk estimates.
- An authorized fictional [400-row example](../examples/fictional_upload_returns.csv) was uploaded successfully and the generated HTML report opened locally. The report showed 148 out-of-sample observations after the 252-day rolling window.
- The five additional advanced validation tabs were visible but their individual outputs were not separately inspected in the live verification. Independent replication and broader input testing remain outstanding. The [captioned dashboard walkthrough](../assets/demo/README.md) has been locally validated; public GitHub media playback verification remains pending.

The public mode does not reproduce the private historical benchmark. The recorded verification applies to the tested deployment, not automatically to future revisions.
