
import numpy as np
import pandas as pd
import yfinance as yf

from risk_metrics import calculate_risk


def load_asset_returns(tickers):

    tickers = [
        ticker.strip().upper()
        for ticker in tickers
    ]

    if not tickers or len(set(tickers)) != len(tickers):
        raise ValueError("Invalid or duplicate tickers")

    prices = yf.download(
        tickers,
        start="2021-01-01",
        end="2026-01-01",
        auto_adjust=True,
        progress=False
    )["Close"]

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    prices = prices.reindex(columns=tickers)
    prices = prices.sort_index()

    if prices.isna().all().any():
        raise ValueError("Missing asset data")

    returns = prices.pct_change(
        fill_method=None
    ).dropna()

    if len(returns) < 252:
        raise ValueError("Insufficient historical data")

    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Invalid historical returns")

    return returns


def construct_portfolio(returns, weights):

    weights = np.asarray(weights, dtype=float)

    if weights.ndim != 1:
        raise ValueError("Weights must be one-dimensional")

    if len(weights) != returns.shape[1]:
        raise ValueError("Asset and weight count mismatch")

    if not np.isfinite(weights).all():
        raise ValueError("Invalid portfolio weights")

    if np.any(weights < 0):
        raise ValueError("Negative weights not supported")

    if not np.isclose(weights.sum(), 1):
        raise ValueError("Weights must total 100%")

    portfolio = returns.to_numpy() @ weights

    return portfolio


if __name__ == "__main__":

    tickers = ["SPY", "QQQ", "GLD", "TLT"]

    weights = [0.25, 0.25, 0.25, 0.25]

    returns = load_asset_returns(tickers)

    portfolio = construct_portfolio(
        returns, weights
    )

    print("\n--- AXIOM MULTI-ASSET ENGINE ---")

    print(f"Assets: {len(tickers)}")
    print(f"Observations: {len(returns):,}")

    print("\nAsset allocations:")

    for ticker, weight in zip(tickers, weights):
        print(f"{ticker}: {weight:.0%}")

    print("\nAsset correlation matrix:")
    print(returns.corr().round(4))

    print(
        f"\nPortfolio daily volatility: "
        f"{portfolio.std(ddof=1)*100:.4f}%"
    )

    covariance = returns.cov().to_numpy()

    w = np.asarray(weights)

    covariance_vol = np.sqrt(
        w @ covariance @ w
    )

    print(
        f"Covariance-based volatility: "
        f"{covariance_vol*100:.4f}%"
    )

    np.testing.assert_allclose(
        covariance_vol,
        portfolio.std(ddof=1)
    )

    print("Covariance consistency: PASSED")

    rng = np.random.default_rng(42)

    simulated = rng.normal(
        portfolio.mean(),
        portfolio.std(ddof=1),
        size=(5000, 252)
    )

    if np.any(simulated <= -1):
        raise ValueError("Invalid simulated returns")

    final_values = 10000 * np.prod(
        1 + simulated, axis=1
    )

    risk = calculate_risk(
        10000, final_values, 99
    )

    print("\n--- MULTI-ASSET RISK AUDIT ---")

    for name, value in risk.items():
        print(f"{name}: {value:,.2f}")

    print("\nMulti-asset engine test completed.")
