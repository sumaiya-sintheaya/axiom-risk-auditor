import numpy as np
from arch import arch_model


def fit_garch(historical, *, allow_nonconverged=False):
    historical = np.asarray(historical, dtype=float)

    if not np.all(np.isfinite(historical)):
        raise ValueError("Invalid historical returns")

    model = arch_model(
        historical * 100,
        mean="Constant",
        vol="GARCH",
        p=1,
        q=1,
        dist="normal",
        rescale=False,
    )

    result = model.fit(disp="off")

    if result.convergence_flag != 0 and not allow_nonconverged:
        raise RuntimeError("GARCH estimation failed to converge")

    return result


if __name__ == "__main__":
    from market_data import returns

    historical = returns[["SPY", "QQQ"]].to_numpy() @ np.array([0.5, 0.5])

    result = fit_garch(historical)

    omega = result.params["omega"]
    alpha = result.params["alpha[1]"]
    beta = result.params["beta[1]"]

    persistence = alpha + beta

    forecast = result.forecast(horizon=1, reindex=False)

    next_volatility = np.sqrt(forecast.variance.iloc[-1, 0])

    print("\n--- AXIOM GARCH INTELLIGENCE ---")

    print(f"Observations: {len(historical):,}")
    print(f"Omega: {omega:.6f}")
    print(f"Alpha: {alpha:.6f}")
    print(f"Beta: {beta:.6f}")
    print(f"Persistence: {persistence:.6f}")

    print(f"Historical daily volatility: {historical.std(ddof=1) * 100:.4f}%")

    print(f"Forecast next-day volatility: {next_volatility:.4f}%")

    print(f"AIC: {result.aic:.4f}")

    print(f"BIC: {result.bic:.4f}")

    print("Optimizer convergence: SUCCESS")

    if persistence < 1:
        print("Variance persistence condition: SATISFIED")
    else:
        print("Variance persistence condition: NOT SATISFIED")
