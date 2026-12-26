# Reproducibility

## Public, independently rerunnable experiments

Reviewed baseline: GitHub archive revision `eb1d9bb7c45baa54ee1881226ed746739b14e099` (ZIP SHA-256 `597ac9a780b15ceabab330d00ae01fb63f43cf5502076a65bc42a455dffc7e9d`).

| Check | Command (from root) | Observed result |
|---|---|---|
| Research Note 01 | `python research/01-var-clustering/experiment.py` | Exhaustive small-path checks passed; regenerated results.csv and paths.csv byte-identical to supplied revision |
| Existing tail and comparison tests | `python -m unittest -v test_tail_forecasts test_model_comparison` | 19 tests passed |
| Staged offline example | `python -m examples.risk_snapshot` | mean 10000, loss probability 40%, VaR 1200, ES 2000 within 1e-8 |
| Staged Research Note 02 | `python research/02-tail-assumptions/experiment.py` | CSV regenerated; see exact values and methodology in Note 02 |

Review environment: Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, Matplotlib 3.10.8. No market data used. Note 01 needs only stdlib. Note 02 is analytical and has no random seed; existing model-comparison tests use deterministic seeds. Benchmark comparisons are not replicated by these commands.

## Full test suite and coverage

The repository contains `uv.lock` and `requirements-freeze.txt`. The configured CI uses Python 3.11.18. From a clean environment with dependency access:
```bash
uv sync --locked
uv run --locked --with coverage coverage run -m pytest -v
uv run --locked --with coverage coverage report --show-missing
uv run --locked --with coverage coverage json -o coverage.json
```
For a dated local SVG snapshot: `uv run --locked --with coverage python .github/scripts/coverage_badge.py coverage.json coverage-badge.svg`.

The locked install was attempted offline during this audit but dependency wheels were not cached (cycler was the reported failure). The full suite, coverage percentage and actual live CI run were **not** reproduced. Do not interpret the 19-test subset as the full suite or the checked-in SVG as current coverage. The CI configuration sets an 80% statement-coverage gate.

## Full historical dashboard

The prior development setup uses Python 3.11 and a locked environment. Public launch depends on an authorized fresh dataset or access to the original private snapshot. Fresh data are a new experiment, not replication. Obtain data permission before enabling network retrieval; no keys or restricted datasets should be committed.

```bash
uv sync --locked
export AXIOM_ALLOW_LIVE_DATA=1
uv run --locked python convergence_engine.py
uv run --locked python advanced_backtest.py
uv run --locked python uncertainty_engine.py
uv run --locked python crisis_replay.py
uv run --locked streamlit run dashboard.py
```

These are intended commands inferred from the source and original instructions, not a verified clean-launch sequence. In particular, convergence CSV is required by the dashboard; some advanced modules use additional CSVs. Custom assets and crisis retrieval may need network access. Historical fingerprints and parameters are in [research_manifest.json](../research_manifest.json). No private files, credentials or private benchmark CSVs are included.

## Offline synthetic risk explorer

[Public-demo candidate](../public-demo/README.md) is a separate, standalone HTML demonstration generated from existing AXIOM numerical functions. It requires no historical data or Python server to open. Rebuild with `python -m examples.synthetic_explorer`; verify with `python -m unittest -v test_synthetic_explorer` and `node public-demo/test-interface.mjs`. Seven Python tests passed; Node logic validated all 90 combinations using a minimal DOM adapter. Real browser rendering, hosting, video and full Streamlit deployment remain pending. See the demo README for the data design and exact hash.
