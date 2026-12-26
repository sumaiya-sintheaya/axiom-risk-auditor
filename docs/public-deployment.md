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

Before advertising the public application:
1. Run GitHub Actions successfully on the deployment pull request.
2. Verify the live website opens without data errors.
3. Change capital, horizon, model and confidence; verify metrics and all five models.
4. Run advanced backtesting, convergence and uncertainty; inspect the actual six validation tabs and model fit warnings.
5. Exercise multi-asset and drawdown/recovery analysis; test with a nonconfidential authorized sample CSV.
6. Confirm no private data files or provider downloads are needed.

Local review ran the NumPy/pandas/SciPy data-boundary and numerical subset. The full locked Streamlit/GARCH integration remains subject to GitHub Actions and live app verification. The public mode does not reproduce the private historical benchmark.
