![AXIOM Risk Auditor — project artwork](assets/axiom-banner.jpg)

# AXIOM Risk Auditor

**Quantitative portfolio risk research and statistical forecast validation** · v0.4.0 source edition

[![Automated tests](https://github.com/sumaiya-sintheaya/axiom-risk-auditor/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/sumaiya-sintheaya/axiom-risk-auditor/actions/workflows/tests.yml)
[![Research](https://img.shields.io/badge/research-reproducible%20synthetic%20experiments-345F74)](research/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Rights](https://img.shields.io/badge/rights-reserved-lightgrey)](COPYRIGHT.md)

AXIOM investigates how distributional assumptions, volatility dynamics and statistical validation change the interpretation of financial risk. It is intended for quantitative finance learners and researchers exploring portfolio risk forecasts, not for production risk certification or investment recommendations.

**[Research](research/) · [Explore the source](docs/architecture.md) · [Technical documentation](docs/) · [Verify results](docs/reproducibility.md) · [Runnable example](examples/) · [Roadmap](ROADMAP.md) · [Release notes](RELEASE_NOTES_v0.4.0.md)**

**Offline synthetic explorer:** [download and open the standalone HTML](public-demo/index.html) ([design and validation](public-demo/README.md)). This separate demonstration presents 90 precomputed synthetic scenarios using AXIOM's source functions; actual browser rendering and public hosting remain pending. **Streamlit live application and recorded video:** not yet independently verified. The original dashboard setup is in [reproducibility](docs/reproducibility.md).

## Explore the research

| Research question | Public evidence | Key result |
|---|---|---|
| Can a risk model match the breach rate yet miss clustered losses? | [Note 01](research/01-var-clustering/) · [Experiment](research/01-var-clustering/experiment.py) | Five breaches in 500 synthetic days give Kupiec p = 1 for all three paths; first-order independence rejects the one-pair path at 5%. |
| How do matched-volatility Gaussian and heavy-tailed assumptions affect extreme loss estimates? | [Note 02](research/02-tail-assumptions/) · [Experiment](research/02-tail-assumptions/experiment.py) · [Notebook](research/02-tail-assumptions/tail_assumptions.ipynb) | At 99% one-day confidence and 1% daily volatility, Gaussian ES is 2.665% and Student-t (df = 5) ES is 3.449% of capital. At 95%, Student-t VaR is lower. |

![Three synthetic breach timelines, each with five breaches over 500 days](research/01-var-clustering/timing.png)

![Matched-variance theoretical Gaussian and Student-t VaR and ES at 95, 99 and 99.9 percent confidence](research/02-tail-assumptions/tails.png)

Both experiments are synthetic or analytical: they do not establish market performance or the superiority of a forecasting model. See the individual research notes for assumptions, units, exact results and reproducibility details.

## Software architecture

```mermaid
flowchart TD
    A["Historical returns / private snapshot or authorized retrieval"] --> B["Portfolio weighting"]
    B --> C["Simulation: Normal / Bootstrap / Student-t"]
    B --> D["Conditional volatility: Gaussian or Student-t GARCH"]
    C --> E["VaR / ES / distribution"]
    D --> E
    B --> F["Rolling one-day forecasts"]
    F --> G["Coverage / independence / ES calibration"]
    G --> H["Forecast scoring / regime sensitivity"]
    E --> I["Streamlit dashboard"]
    H --> I
    J["Independent synthetic research experiments"] --> K["CSV / figures / research notes"]
```

[Component map and file-level architecture](docs/architecture.md) · [Methodology and definitions](docs/methodology.md)

### Implemented source modules

| Capability | Source |
|---|---|
| Portfolio inputs and daily weighted returns | [market_data.py](market_data.py), [multi_asset_engine.py](multi_asset_engine.py) |
| Gaussian and Student-t simulation; historical bootstrap | [model_comparison.py](model_comparison.py), [dashboard.py](dashboard.py) |
| Conditional volatility | [garch_engine.py](garch_engine.py), [garch_student_engine.py](garch_student_engine.py), [garch_simulation.py](garch_simulation.py) |
| Tail risk, drawdown and recovery | [risk_metrics.py](risk_metrics.py), [tail_forecasts.py](tail_forecasts.py), [crisis_replay.py](crisis_replay.py) |
| Rolling backtests and forecast comparison | [advanced_backtest.py](advanced_backtest.py), [es_calibration.py](es_calibration.py), [forecast_comparison.py](forecast_comparison.py) |
| Regime analysis and sensitivity | [market_regimes.py](market_regimes.py), [regime_sensitivity.py](regime_sensitivity.py), [ranking_stability.py](ranking_stability.py) |
| Dashboard and reporting | [dashboard.py](dashboard.py) · [limitations](docs/limitations.md) |

Presence of implementation is not a claim that every integration was tested in the current review.

## Verify without market data

From the repository root, reproduce the first research note using Python 3.9+ and the standard library:

```bash
python research/01-var-clustering/experiment.py
```

With NumPy and SciPy installed:

```bash
python -m examples.risk_snapshot
python research/02-tail-assumptions/experiment.py
python -m unittest -v test_tail_forecasts test_model_comparison
```

[Exact expected outputs and validation scope](docs/reproducibility.md). The 19-test subset was run on the supplied baseline snapshot; it is not the full CI suite.

The full dashboard uses external market data or a private benchmark snapshot and generated CSVs. See the [full setup and constraints](docs/reproducibility.md) before launching. Do not confuse a fresh download with reproduction of the preserved historical benchmark.

## Engineering & research integrity

- [CI configuration](.github/workflows/tests.yml) · [coverage workflow](docs/reproducibility.md#full-test-suite-and-coverage)
- [Research manifest](research_manifest.json) records prior private benchmark fingerprints and experimental parameters; those inputs are not publicly distributed.
- The checked-in [coverage SVG](coverage-badge.svg) is a historical snapshot, not a live verification of this revision. Consult Actions reports before claiming current coverage.
- [Limitations](docs/limitations.md) · [Citation](CITATION.cff) · [Contributing](CONTRIBUTING.md) · [Rights and permissions](COPYRIGHT.md)

**Creator, Project Owner & Lead Developer:** Sheikh Sumaiya Sintheaya.

Copyright © 2026 Sheikh Sumaiya Sintheaya. All rights reserved in original contributions. No open-source license is assigned. Developed as a student research and software portfolio project with AI-assisted coding, debugging and documentation.
