# Selected Python API

These functions are imported from repository-root modules (not yet from a distributed engine package). Run examples from the repository root.

| Function | Input | Output / errors |
|---|---|---|
| [risk_metrics.calculate_risk](../risk_metrics.py) | initial value, finite 1-D terminal values, confidence between 0 and 100 | Dict with terminal-value summaries, loss probability (%), VaR and ES; ValueError for invalid arrays/confidence |
| [risk_metrics.empirical_expected_shortfall](../risk_metrics.py) | finite 1-D losses, confidence | Float tail mean in input units; ValueError for invalid input |
| [model_comparison.simulate_models](../model_comparison.py) | daily_return, daily_volatility, trading_days, num_simulations, df, seed | Pair of 2-D Gaussian and Student-t return arrays; ValueError on invalid inputs or return <= −1 |
| [model_comparison.calculate_risk](../model_comparison.py) | simulated return array, days, confidence, initial_value | (VaR, ES) dollar tuple; ValueError for invalid horizon, capital or returns |
| [tail_forecasts.normal_expected_shortfall](../tail_forecasts.py) | mu, sigma, confidence | Analytical positive-loss ES in decimal-return units |
| [tail_forecasts.student_t_expected_shortfall](../tail_forecasts.py) | mu, sigma, df > 2, confidence | Analytical variance-standardized Student-t ES; invalid inputs raise ValueError |
| [forecast_scoring.quantile_score](../forecast_scoring.py) | aligned loss / VaR arrays and confidence | Array of upper-tail quantile losses; invalid inputs raise ValueError |
| [forecast_scoring.fz0_score](../forecast_scoring.py) | aligned loss / VaR / ES arrays, confidence | Array of joint scores; requires ES >= VaR > 0 |

```python
from risk_metrics import calculate_risk
result = calculate_risk(10_000, [8000, 9000, 10000, 11000, 12000], 80)
print(result['expected_shortfall'])  # 2000.0
```

[Full deterministic example](../examples/risk_snapshot.py); [reproducibility](reproducibility.md).
