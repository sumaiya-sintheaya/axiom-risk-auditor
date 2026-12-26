import numpy as np

from arch import arch_model
from risk_metrics import calculate_risk


def fit_garch_student(historical, *, allow_nonconverged=False):
    historical = np.asarray(historical, dtype=float)

    if not np.isfinite(historical).all():
        raise ValueError("Invalid historical returns")

    model = arch_model(
        historical * 100,
        mean="Constant",
        vol="GARCH",
        p=1,
        q=1,
        dist="t",
        rescale=False,
    )

    result = model.fit(disp="off")

    if result.convergence_flag != 0 and not allow_nonconverged:
        raise RuntimeError("GARCH Student-t estimation failed")

    return result


def simulate_garch_student(result, shape, seed=42):
    rng = np.random.default_rng(seed)

    n, days = shape

    mu = float(result.params["mu"])
    omega = float(result.params["omega"])
    alpha = float(result.params["alpha[1]"])
    beta = float(result.params["beta[1]"])
    nu = float(result.params["nu"])

    if nu <= 2:
        raise ValueError("Invalid degrees of freedom")

    forecast = result.forecast(horizon=1, reindex=False)

    initial_variance = float(forecast.variance.iloc[-1, 0])

    variance = np.full(n, initial_variance)

    simulated = np.zeros(shape)

    scale = np.sqrt((nu - 2) / nu)

    for day in range(days):
        shocks = rng.standard_t(nu, size=n) * scale

        residuals = np.sqrt(variance) * shocks

        simulated[:, day] = (mu + residuals) / 100

        variance = omega + alpha * residuals**2 + beta * variance

    if not np.isfinite(simulated).all():
        raise ValueError("Invalid simulated returns")

    if np.any(simulated <= -1):
        raise ValueError("Return below -100%")

    return simulated


if __name__ == "__main__":
    from market_data import returns
    from garch_engine import fit_garch

    historical = returns.sort_index()[["SPY", "QQQ"]].to_numpy() @ np.array([0.5, 0.5])

    fitted = fit_garch_student(historical)

    normal = fit_garch(historical)

    print("\n--- AXIOM GARCH STUDENT-T ---")

    print(f"Observations: {len(historical):,}")

    for name, value in fitted.params.items():
        print(f"{name}: {value:.6f}")

    persistence = fitted.params["alpha[1]"] + fitted.params["beta[1]"]

    print(f"Persistence: {persistence:.6f}")

    print(f"Normal GARCH AIC: {normal.aic:.4f}")
    print(f"Student-t GARCH AIC: {fitted.aic:.4f}")

    print(f"Normal GARCH BIC: {normal.bic:.4f}")
    print(f"Student-t GARCH BIC: {fitted.bic:.4f}")

    print("Optimizer convergence: SUCCESS")

    for days in [1, 21, 252]:
        samples = simulate_garch_student(fitted, (5000, days))

        final_values = 10000 * np.prod(1 + samples, axis=1)

        risk = calculate_risk(10000, final_values, 99)

        print(f"\nHorizon: {days} trading days")

        print(f"99% VaR: ${risk['value_at_risk']:,.2f}")

        print(f"Expected Shortfall: ${risk['expected_shortfall']:,.2f}")

        print(f"Probability of loss: {risk['probability_of_loss']:.2f}%")

    print("\nGARCH Student-t engine test completed.")
