import numpy as np
from risk_metrics import calculate_risk

initial_value = 10000
num_simulations = 5000
trading_days = 252

daily_return = 0.0003
daily_volatility = 0.01

rng = np.random.default_rng(42)

shape = (num_simulations, trading_days)

shock_a = rng.standard_normal(shape)
shock_b = rng.standard_normal(shape)

print("--- PORTFOLIO CORRELATION AUDIT ---")

for correlation in [0.0, 0.5, 1.0]:
    returns_a = daily_return + daily_volatility * shock_a

    returns_b = daily_return + daily_volatility * (
        correlation * shock_a + np.sqrt(1 - correlation**2) * shock_b
    )

    portfolio_returns = 0.5 * returns_a + 0.5 * returns_b

    final_values = initial_value * np.prod(1 + portfolio_returns, axis=1)

    risk = calculate_risk(initial_value, final_values)

    print(f"\nCorrelation: {correlation}")
    print(f"Probability of loss: {risk['probability_of_loss']:.2f}%")
    print(f"95% VaR: ${risk['value_at_risk']:,.2f}")
    print(f"Expected Shortfall: ${risk['expected_shortfall']:,.2f}")
