import numpy as np
import pandas as pd
from scipy.stats import norm, t


def estimate_tail_risk(returns, capital, confidence):
    mu = returns.mean()
    sigma = returns.std(ddof=1)

    p = confidence / 100
    tail = 1 - p
    z = norm.ppf(p)

    normal_var = capital * (sigma * z - mu)
    normal_es = capital * (
        sigma * norm.pdf(z) / tail - mu
    )

    df = 5
    q = t.ppf(p, df)
    scale = sigma * np.sqrt((df - 2) / df)

    student_var = capital * (scale * q - mu)
    student_es = capital * (
        scale * (df + q**2) / (df - 1)
        * t.pdf(q, df) / tail - mu
    )

    losses = np.sort(-capital * returns)[::-1]

    historical_var = np.quantile(
        losses, p, method="inverted_cdf"
    )

    tail_count = len(losses) * tail
    whole = int(np.floor(tail_count))
    fraction = tail_count - whole

    historical_es = (
        losses[:whole].sum()
        + fraction * losses[whole]
    ) / tail_count

    return {
        "Normal": (normal_var, normal_es),
        "Historical": (historical_var, historical_es),
        "Student-t": (student_var, student_es)
    }


def run_uncertainty(
    historical,
    capital=10000,
    repetitions=1000,
    block_size=20
):
    historical = np.asarray(historical, dtype=float)
    n = len(historical)

    if not 2 <= block_size <= n:
        raise ValueError("Invalid block size")

    if not np.isfinite(historical).all():
        raise ValueError("Invalid historical returns")

    rng = np.random.default_rng(42)
    blocks_needed = int(np.ceil(n / block_size))

    results = []

    for confidence in [95, 99]:

        original = estimate_tail_risk(
            historical, capital, confidence
        )

        estimates = {model: [] for model in original}

        for _ in range(repetitions):

            starts = rng.integers(
                0, n - block_size + 1,
                size=blocks_needed
            )

            sample = np.concatenate([
                historical[s:s + block_size]
                for s in starts
            ])[:n]

            risks = estimate_tail_risk(
                sample, capital, confidence
            )

            for model, values in risks.items():
                estimates[model].append(values)

        for model, values in estimates.items():

            values = np.asarray(values)

            for j, metric in enumerate(["VaR", "ES"]):

                lower, upper = np.percentile(
                    values[:, j], [2.5, 97.5]
                )

                results.append({
                    "Model": model,
                    "Confidence": confidence,
                    "Metric": metric,
                    "Estimate ($)": original[model][j],
                    "Lower Bound ($)": lower,
                    "Upper Bound ($)": upper,
                    "Interval Width ($)": upper - lower,
                    "Bootstrap SD ($)": np.std(
                        values[:, j], ddof=1
                    )
                })

        print(f"Completed uncertainty audit: {confidence}%")

    return pd.DataFrame(results)


if __name__ == "__main__":

    from market_data import returns

    historical = (
        returns.sort_index()[["SPY", "QQQ"]]
        .to_numpy()
        @ np.array([0.5, 0.5])
    )

    print("\n--- AXIOM UNCERTAINTY INTELLIGENCE ---")

    results = run_uncertainty(historical)

    print(results.round(4).to_string(index=False))

    results.to_csv(
        "uncertainty_results.csv",
        index=False
    )

    print("\nUncertainty results saved successfully.")
