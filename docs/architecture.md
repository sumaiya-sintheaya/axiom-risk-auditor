# AXIOM architecture

The v0.4.0 source edition is a collection of Python modules at repository root. [The installable package](../src/axiom_risk_auditor/__init__.py) currently exposes a version-printing CLI; it does not yet package the full engine. The source layout and current Streamlit launch path are preserved intentionally.

```mermaid
flowchart LR
    A["market_data / multi_asset_engine — local historical mode"] --> B["Portfolio returns"]
    P["public_data — fictional or visitor CSV"] --> B
    B --> C["dashboard.generate_returns"]
    C --> D["risk_metrics"]
    B --> E["advanced_backtest"]
    E --> F["forecast_evaluation / forecast_comparison"]
    E --> G["regime_audit / regime_sensitivity"]
    F --> H["Streamlit views"]
    G --> H
    D --> H
    B --> I["convergence / uncertainty / crisis scripts"]
    I --> J["Generated CSVs (private mode)"]
    J --> H
    I --> K["In-memory calculations (public mode)"]
    K --> H
```

| Boundary | Files | Contract |
|---|---|---|
| Public data | [public_data](../public_data.py) | Seeded fictional decimal returns or validated authorized visitor CSV; no provider requests |
| Private data | [market_data](../market_data.py), [multi_asset_engine](../multi_asset_engine.py) | Chronological adjusted-price returns; private data or explicitly authorized download |
| Simulation | [model_comparison](../model_comparison.py), [GARCH](../garch_engine.py), [Student-t GARCH](../garch_student_engine.py), [GARCH simulation](../garch_simulation.py) | Arrays of simulated decimal returns; validation rejects invalid inputs |
| Risk | [risk_metrics](../risk_metrics.py), [tail_forecasts](../tail_forecasts.py) | Positive losses, negative gains; dollar or return units as caller chooses |
| Forecasting | [advanced_backtest](../advanced_backtest.py), [backtest](../backtest.py), [es_calibration](../es_calibration.py) | Chronological history to rolling forecasts and test summaries |
| Scoring | [forecast_scoring](../forecast_scoring.py), [forecast_comparison](../forecast_comparison.py) | Aligned loss and forecast arrays; lower scores are better |
| Regimes | [market_regimes](../market_regimes.py), [regime_evaluation](../regime_evaluation.py), [regime_sensitivity](../regime_sensitivity.py), [ranking_stability](../ranking_stability.py) | Prior-information classification and aligned evaluation |
| Interface | [dashboard](../dashboard.py), [validation](../backtest_dashboard.py), [forecast performance](../forecast_performance_dashboard.py), [regime](../regime_dashboard.py), [sensitivity](../sensitivity_dashboard.py) | Streamlit pages and tables; some require pre-generated results |
| Research | [research](../research/), [manifest](../research_manifest.py) | Self-contained public experiment artifacts and private-data fingerprints |

In public mode, on-demand diagnostics operate on the selected return source in memory rather than private generated CSVs. The local historical workflow retains its separate original data and CSV prerequisites. See [public deployment](public-deployment.md).
