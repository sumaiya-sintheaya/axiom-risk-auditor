import numpy as np

from garch_engine import fit_garch
from risk_metrics import calculate_risk


def simulate_garch(result, shape, seed=42):
    rng = np.random.default_rng(seed)

    n, days = shape

    mu = result.params["mu"]
    omega = result.params["omega"]
    alpha = result.params["alpha[1]"]
    beta = result.params["beta[1]"]

    initial_variance = float(
        result.forecast(horizon=1, reindex=False).variance.iloc[-1, 0]
    )

    variance = np.full(n, initial_variance)

    simulated = np.zeros(shape)

    for day in range(days):
        shocks = rng.standard_normal(n)

        residuals = np.sqrt(variance) * shocks

        simulated[:, day] = (mu + residuals) / 100

        variance = omega + alpha * residuals**2 + beta * variance

    if not np.all(np.isfinite(simulated)):
        raise ValueError("Invalid GARCH simulation")

    if np.any(simulated <= -1):
        raise ValueError("Return below -100%")

    return simulated


if __name__ == "__main__":
    from market_data import returns

    historical = returns[["SPY", "QQQ"]].to_numpy() @ np.array([0.5, 0.5])

    result = fit_garch(historical)

    print("\n--- DYNAMIC VOLATILITY SIMULATION ---")

    for days in [1, 21, 252]:
        samples = simulate_garch(result, (5000, days))

        final_values = 10000 * np.prod(1 + samples, axis=1)

        risk = calculate_risk(10000, final_values, 99)

        print(f"\nHorizon: {days} trading days")
        print(f"Simulation matrix: {samples.shape}")

        print(f"First-day volatility: {samples[:, 0].std(ddof=1) * 100:.4f}%")

        print(f"99% VaR: ${risk['value_at_risk']:,.2f}")

        print(f"Expected Shortfall: ${risk['expected_shortfall']:,.2f}")

        print(f"Probability of loss: {risk['probability_of_loss']:.2f}%")
