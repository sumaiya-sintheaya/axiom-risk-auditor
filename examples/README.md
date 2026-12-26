# Runnable examples

From repository root, with NumPy installed:

```bash
python -m examples.risk_snapshot
```

This deterministic case has a $10,000 starting value and five equally weighted **synthetic** final values ($8k, $9k, $10k, $11k, $12k). Confidence is 80%; the example deliberately uses a small sample to make the calculation inspectable.

Expected results: mean $10,000; probability of loss 40%; linearly interpolated VaR $1,200; empirical ES $2,000. The script asserts each figure (absolute tolerance 1e-8). No live data, credentials or model fit is required. It demonstrates the existing risk engine, not actual portfolio risk.
