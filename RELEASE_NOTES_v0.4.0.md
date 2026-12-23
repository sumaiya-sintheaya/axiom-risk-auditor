# AXIOM RISK AUDITOR v0.4.0

Release date: December 23, 2026

## Overview

Version 0.4.0 expands AXIOM into a quantitative
portfolio risk research and statistical forecast
validation framework.

## Research Capabilities

- Gaussian Monte Carlo forecasting
- Historical bootstrap forecasting
- Student-t Monte Carlo forecasting
- Gaussian GARCH forecasting
- Student-t GARCH forecasting
- Value at Risk and Expected Shortfall
- Drawdown and recovery analysis
- Historical crisis replay
- Kupiec and Christoffersen backtesting
- Exact binomial coverage testing
- Expected Shortfall calibration
- Quantile and joint FZ0 forecast scoring
- HAC-adjusted comparative forecast inference
- Holm multiple-testing correction
- Causal market regime classification
- Volatility clustering diagnostics
- Parameter sensitivity analysis
- Model ranking robustness
- SHA-256 research input verification

## Historical Benchmark

- 1,254 historical trading observations
- 1,002 forecast observations per model and confidence
- Five forecasting models
- Two confidence levels
- 10,020 forecast records
- Nine regime sensitivity configurations
- 962 common sensitivity observations
- 8,658 regime assignments
- 270 sensitivity result records
- 540 ranking records

## Key Research Finding

At 99% confidence during high-volatility conditions,
GARCH Student-t ranked first under both quantile
and joint FZ0 scoring across all nine tested regime
configurations.

Its observed breach rates ranged from 0.9464%
to 1.9231%, with a mean absolute coverage gap
of 0.3673 percentage points.

These findings are descriptive and do not establish
statistical superiority or future performance.

## Software Validation

- 238 automated tests passed
- Fresh locked-environment installation verified
- Python 3.11.18 tested
- Dependency consistency verified
- Portable frozen requirements generated
- Historical and forecast fingerprints verified
- Six statistical validation dashboard tabs verified
- Original AXIOM dashboard identity preserved

## Reproducibility

The project includes a dependency lock file,
frozen requirements and a research manifest.

Independent reproduction of the historical benchmark
requires access to the corresponding historical
data and forecast records.

## Limitations

AXIOM remains an educational quantitative finance
research prototype.

Historical results are sample-specific.
Sensitivity configurations are not independent
experiments. Forecasting models are not refitted
during regime sensitivity analysis.

The software is not a certified production risk
management system or investment advisory service.
