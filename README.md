![AXIOM Risk Auditor — project artwork](assets/axiom-banner.jpg)

# AXIOM Risk Auditor

**Quantitative portfolio risk research and statistical forecast validation** · v0.4.0 source edition

[![Automated tests](https://github.com/sumaiya-sintheaya/axiom-risk-auditor/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/sumaiya-sintheaya/axiom-risk-auditor/actions/workflows/tests.yml)
[![Statement coverage snapshot: 84.2% (PR #6)](coverage-badge.svg)](https://github.com/sumaiya-sintheaya/axiom-risk-auditor/actions/runs/51919750531)
[![Research](https://img.shields.io/badge/research-reproducible%20synthetic%20experiments-345F74)](research/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-blue)](LICENSE)
[![Source](https://img.shields.io/badge/Source-Available-blue)](LICENSE)
[![CLA verification](https://img.shields.io/badge/CLA%20verification-Required-2EA44F)](CONTRIBUTING.md)
[![Contributions](https://img.shields.io/badge/Feedback-Welcome-345F74)](CONTRIBUTING.md)
[![Citation](https://img.shields.io/badge/Citation-Available-2EA44F)](CITATION.cff)
[![Commercial licensing](https://img.shields.io/badge/Commercial%20licensing-By%20agreement-8250DF)](COPYRIGHT.md#commercial-licensing)

AXIOM investigates how distributional assumptions, volatility dynamics and statistical validation change the interpretation of financial risk. It is intended for quantitative finance learners and researchers exploring portfolio risk forecasts, not for production risk certification or investment recommendations.

**[Research](research/) · [Explore the source](docs/architecture.md) · [Technical documentation](docs/) · [Verify results](docs/reproducibility.md) · [Runnable example](examples/) · [Roadmap](ROADMAP.md) · [Release notes](RELEASE_NOTES_v0.4.0.md)**

## Try the full research dashboard

**[Launch AXIOM Risk Auditor](https://axiom-risk-auditor.streamlit.app/)** — public, interactive Streamlit application. No GitHub account is needed to explore the demo.

The hosted application runs the actual quantitative engines on seeded fictional returns by default, or an authorized daily-returns CSV supplied by a visitor. No market-data provider is contacted in public mode. The fictional demonstration is not a market-performance backtest.

- Compare five probability models, VaR, expected shortfall and simulated portfolio distributions.
- Run rolling forecast validation, convergence diagnostics, multi-asset audits, uncertainty estimation and fictional stress-window replay.
- Try the [fictional upload example](examples/fictional_upload_returns.csv) and export the HTML quantitative risk audit.

[Public deployment and data boundary](docs/public-deployment.md) · [Reproduction and verification evidence](docs/reproducibility.md)

**85-second silent dashboard walkthrough** · [Direct MP4 download](https://raw.githubusercontent.com/sumaiya-sintheaya/axiom-risk-auditor/main/assets/demo/axiom-demo.mp4) · [Caption transcript and media details](assets/demo/README.md)

https://github.com/user-attachments/assets/0a8468dd-3c9b-4f4a-8472-127f50e415ea

[![Fictional stress replay and extended recovery trajectory](assets/screenshots/drawdown-recovery.webp)](docs/screenshots.md)

**[View the full dashboard screenshot gallery](docs/screenshots.md)** — actual interface captures of five-model comparison, statistical validation, convergence, uncertainty and stress replay.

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
    A["Private snapshot or authorized retrieval (local mode)"] --> B["Portfolio weighting"]
    P["Seeded fictional returns or authorized CSV (public mode)"] --> B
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
| Portfolio inputs and daily weighted returns | [public_data.py](public_data.py), [market_data.py](market_data.py), [multi_asset_engine.py](multi_asset_engine.py) |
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

Run the full public-mode dashboard locally without market data from a locked environment:

```bash
uv sync --locked
AXIOM_PUBLIC_MODE=1 uv run --locked streamlit run dashboard.py
```

The private historical workflow is separate. A fresh download does not reproduce the preserved historical benchmark. See [full setup and constraints](docs/reproducibility.md).

## Engineering & research integrity

- [CI configuration](.github/workflows/tests.yml) · [coverage workflow](docs/reproducibility.md#full-test-suite-and-coverage)
- [Research manifest](research_manifest.json) records prior private benchmark fingerprints and experimental parameters; those inputs are not publicly distributed.
- The [coverage snapshot](coverage-badge.svg) records **84.2% statement coverage** (1,849 of 2,195 statements) from the [PR #6 CI run](https://github.com/sumaiya-sintheaya/axiom-risk-auditor/actions/runs/51919750531), 26 December 2026. It is not a live coverage claim for later revisions.
- [Limitations](docs/limitations.md) · [Citation](CITATION.cff) · [Contributing](CONTRIBUTING.md) · [Rights and permissions](COPYRIGHT.md)

**Creator, Project Owner & Lead Developer:** Sheikh Sumaiya Sintheaya.

Copyright © 2026 Sheikh Sumaiya Sintheaya.

Axiom Risk Auditor is source-available under the [PolyForm Noncommercial License 1.0.0](LICENSE). All rights not granted under the applicable license are reserved.

See [Copyright and Ownership](COPYRIGHT.md) for attribution, ownership and commercial licensing information.

Developed as an independent student research and software project. AI tools were used during development, including documentation and debugging.
