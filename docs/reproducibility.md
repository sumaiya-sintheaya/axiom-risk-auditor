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

The initial offline audit could not install uncached dependency wheels; its 19-test subset was not the full suite. Subsequently, the [PR #6 CI run](https://github.com/sumaiya-sintheaya/axiom-risk-auditor/actions/runs/51919750531) passed on 26 December 2026, with 84.2% statement coverage (2,195 measured, 346 missed, 1,849 covered), above the configured 80% gate. The linked SVG is a snapshot calculated from the observed CI summary, not a newly executed local coverage report or evidence for a later revision. The precise PR and run link identify the measured revision.

## Full public-mode dashboard

[Open the hosted dashboard](https://axiom-risk-auditor.streamlit.app/), or run:

```bash
uv sync --locked
AXIOM_PUBLIC_MODE=1 uv run --locked streamlit run dashboard.py
```

The project owner verified the deployed application in a signed-out incognito window. The default fictional four-asset data, advanced coverage table, convergence, multi-asset audit, uncertainty and replay were exercised; a fictional 400-row CSV upload also produced a downloadable HTML audit. See [public deployment](public-deployment.md) for the evidence and remaining verification scope. This does not constitute independent external replication.

## Private/local historical dashboard

The prior development setup uses Python 3.11 and a locked environment. Historical-mode launch depends on an authorized fresh dataset or access to the original private snapshot. Fresh data are a new experiment, not replication. Obtain data permission before enabling network retrieval; no keys or restricted datasets should be committed.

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

[Public-demo candidate](../public-demo/README.md) is a separate, standalone HTML demonstration generated from existing AXIOM numerical functions. It requires no historical data or Python server to open. Rebuild with `python -m examples.synthetic_explorer`; verify with `python -m unittest -v test_synthetic_explorer` and `node public-demo/test-interface.mjs`. Seven Python tests passed; Node logic validated all 90 combinations using a minimal DOM adapter. The separate [hosted static explorer](https://sumaiya-sintheaya.github.io/axiom-risk-auditor/) was browser-tested by the project owner. It is a limited precomputed companion, not the full Streamlit dashboard. See the static explorer README for the data design and exact hash. A separate [recorded full-engine Streamlit walkthrough](../assets/demo/README.md) has been edited and locally validated; public playback verification remains pending.
