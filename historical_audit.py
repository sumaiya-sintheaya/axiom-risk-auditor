import numpy as np
from market_data import returns
from risk_metrics import calculate_risk

initial_value = 10000
num_simulations = 5000
trading_days = 252

weights = np.array([0.5, 0.5])

historical_returns = returns.to_numpy() @ weights

daily_mean = np.mean(historical_returns)
daily_volatility = np.std(historical_returns, ddof=1)

rng = np.random.default_rng(42)

shape = (num_simulations, trading_days)

# Normal Monte Carlo model

normal_returns = rng.normal(daily_mean, daily_volatility, size=shape)

# Historical bootstrap model

bootstrap_returns = rng.choice(historical_returns, size=shape, replace=True)

# Compare both models

models = {
    "Normal Monte Carlo": normal_returns,
    "Historical Bootstrap": bootstrap_returns,
}

print("\n--- HISTORICAL PORTFOLIO AUDIT ---")

for name, simulated_returns in models.items():
    final_values = initial_value * np.prod(1 + simulated_returns, axis=1)

    risk = calculate_risk(initial_value, final_values)

    print(f"\n--- {name} ---")

    for metric, value in risk.items():
        print(f"{metric}: {value:,.2f}")
