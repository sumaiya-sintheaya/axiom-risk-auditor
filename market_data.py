import yfinance as yf
import pandas as pd

tickers = ["SPY", "QQQ"]


from pathlib import Path
import hashlib
import json
import os

snapshot = (
    Path(__file__).resolve().parent / "data_private" / "benchmark-20261204-153125"
)

if snapshot.is_dir():
    metadata = json.loads((snapshot / "metadata.json").read_text())

    for filename, expected_hash in metadata["sha256"].items():
        actual_hash = hashlib.sha256((snapshot / filename).read_bytes()).hexdigest()

        if actual_hash != expected_hash:
            raise RuntimeError(f"Data integrity check failed: {filename}")

    prices = pd.read_csv(
        snapshot / "historical_prices.csv",
        index_col="Date",
        parse_dates=True,
        float_precision="round_trip",
    )

    returns = pd.read_csv(
        snapshot / "historical_returns.csv",
        index_col="Date",
        parse_dates=True,
        float_precision="round_trip",
    )

    prices = prices[tickers]
    returns = returns[tickers]

    if len(returns) != metadata["observations"]:
        raise RuntimeError("Observation count mismatch")

    pd.testing.assert_frame_equal(
        prices.pct_change(fill_method=None).dropna(),
        returns,
        check_freq=False,
        check_exact=False,
        rtol=1e-9,
        atol=1e-12,
    )

    print("Data source: PRESERVED HISTORICAL SNAPSHOT")
    print("SHA-256 integrity verification: PASSED")

elif os.getenv("AXIOM_ALLOW_LIVE_DATA") == "1":
    data = yf.download(
        tickers, start="2021-01-01", end="2026-01-01", auto_adjust=True, progress=False
    )

    if data is None or data.empty:
        raise RuntimeError("Market data download failed.")

    prices = data["Close"][tickers].dropna()

    returns = prices.pct_change(fill_method=None).dropna()

    print("Data source: FRESH DOWNLOAD")
    print("Warning: Benchmark reproducibility not guaranteed.")

else:
    raise RuntimeError(
        "Historical snapshot unavailable. "
        "Set AXIOM_ALLOW_LIVE_DATA=1 "
        "to explicitly allow a fresh download."
    )


print("--- HISTORICAL MARKET DATA ---")

print("\nLatest five price observations:")
print(prices.tail())

print("\nTrading days analyzed:")
print(len(returns))

print("\nAverage daily returns (%):")
print(returns.mean() * 100)

print("\nDaily volatility (%):")
print(returns.std() * 100)

print("\nCorrelation matrix:")
print(returns.corr())
