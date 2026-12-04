import numpy as np

rng = np.random.default_rng(42)

initial_investment = 10000
daily_return = 0.0003
daily_volatility = 0.01
trading_days = 252
num_simulations = 5000

returns = rng.normal(
    loc=daily_return, scale=daily_volatility, size=(num_simulations, trading_days)
)

portfolio_values = initial_investment * np.cumprod(1 + returns, axis=1)

final_values = portfolio_values[:, -1]

print("Number of simulations:", num_simulations)
print("Trading days:", trading_days)
print("Simulation matrix:", portfolio_values.shape)

print("\nFirst 10 final portfolio values:")
print(np.round(final_values[:10], 2))
# Financial risk metrics

average_value = np.mean(final_values)

losses = initial_investment - final_values

probability_of_loss = np.mean(losses > 0) * 100

var_95 = np.percentile(losses, 95)

tail_count = int(num_simulations * 0.05)

expected_shortfall = np.mean(
    np.sort(losses)[-tail_count:]
)

print("\n--- FINANCIAL RISK REPORT ---")
print(f"Average final value: ${average_value:,.2f}")
print(f"Probability of loss: {probability_of_loss:.2f}%")
print(f"95% Value at Risk: ${var_95:,.2f}")
print(f"95% Expected Shortfall: ${expected_shortfall:,.2f}")
# Portfolio risk visualization

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

plt.hist(final_values, bins=60, edgecolor="white")

plt.axvline(
    initial_investment,
    color="black",
    linestyle="--",
    label="Initial investment"
)

plt.axvline(
    initial_investment - var_95,
    color="red",
    linestyle="--",
    label="95% VaR threshold"
)

plt.title("Axiom Risk Auditor - Portfolio Distribution")
plt.xlabel("Final Portfolio Value ($)")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()

plt.savefig("risk_distribution.png", dpi=200)
plt.close()

print("\nRisk distribution graph saved successfully.")