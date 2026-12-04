import numpy as np
import pandas as pd

from garch_engine import fit_garch
from garch_simulation import simulate_garch
from risk_metrics import calculate_risk


def run_convergence(historical):
    historical = np.asarray(historical, dtype=float)

    mu = historical.mean()
    sigma = historical.std(ddof=1)

    fitted = fit_garch(historical)

    models = ["Normal", "Historical", "Student-t", "GARCH"]

    results = []

    for model in models:
        for n in [5000, 20000, 100000]:
            var_values = []
            es_values = []

            for seed in range(10):
                rng = np.random.default_rng(seed)

                if model == "Normal":
                    samples = rng.normal(mu, sigma, size=n)

                elif model == "Historical":
                    samples = rng.choice(historical, size=n, replace=True)

                elif model == "Student-t":
                    samples = mu + sigma * np.sqrt(3 / 5) * rng.standard_t(5, size=n)

                else:
                    samples = simulate_garch(fitted, (n, 1), seed=seed).ravel()

                if not np.all(np.isfinite(samples)):
                    raise ValueError("Invalid returns")

                if np.any(samples <= -1):
                    raise ValueError("Return below -100%")

                final_values = 10000 * (1 + samples)

                risk = calculate_risk(10000, final_values, 99)

                var_values.append(risk["value_at_risk"])

                es_values.append(risk["expected_shortfall"])

            results.append(
                {
                    "Model": model,
                    "Simulations": n,
                    "Mean VaR ($)": np.mean(var_values),
                    "VaR SD ($)": np.std(var_values, ddof=1),
                    "Mean ES ($)": np.mean(es_values),
                    "ES SD ($)": np.std(es_values, ddof=1),
                }
            )

            print(f"Completed: {model} | {n:,}")

    return pd.DataFrame(results)


if __name__ == "__main__":
    from market_data import returns

    historical = returns.sort_index()[["SPY", "QQQ"]].to_numpy() @ np.array([0.5, 0.5])

    print("\n--- AXIOM CONVERGENCE DIAGNOSTICS ---")

    results = run_convergence(historical)

    print(results.round(4).to_string(index=False))

    results.to_csv("convergence_results.csv", index=False)

    print("\nConvergence results saved successfully.")
