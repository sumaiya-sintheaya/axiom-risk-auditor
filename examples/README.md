# Runnable examples

From repository root, with NumPy installed:

```bash
python -m examples.risk_snapshot
```

This deterministic case has a $10,000 starting value and five equally weighted **synthetic** final values ($8k, $9k, $10k, $11k, $12k). Confidence is 80%; the example deliberately uses a small sample to make the calculation inspectable.

Expected results: mean $10,000; probability of loss 40%; linearly interpolated VaR $1,200; empirical ES $2,000. The script asserts each figure (absolute tolerance 1e-8). No live data, credentials or model fit is required. It demonstrates the existing risk engine, not actual portfolio risk.

## Public-mode example upload

[fictional_upload_returns.csv](fictional_upload_returns.csv) contains 400 aligned daily decimal-return observations for four fictional TEST_A–TEST_D assets, drawn from the seeded demonstration dataset. Dates are a fictional observation index, not market history. Upload using the public dashboard’s authorized CSV option. This sample contains no historical market data or private records. The owner tested the upload and HTML report; the report displayed 148 rolling out-of-sample observations.
