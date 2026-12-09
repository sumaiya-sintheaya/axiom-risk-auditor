import math
from statistics import NormalDist

import numpy as np
import pandas as pd


def kupiec_test(breaches, observations, expected_rate):
    if not isinstance(observations, (int, np.integer)) or observations <= 0:
        raise ValueError("Observations must be a positive integer")
    if not isinstance(breaches, (int, np.integer)) or not 0 <= breaches <= observations:
        raise ValueError("Breaches must be an integer between zero and observations")
    if not np.isfinite(expected_rate) or not 0 < expected_rate < 1:
        raise ValueError("Expected rate must be strictly between zero and one")
    observed_rate = breaches / observations
    loss_term = breaches * math.log(observed_rate / expected_rate) if breaches else 0
    no_loss_term = ((observations - breaches) * math.log((1 - observed_rate) / (1 - expected_rate))
                    if breaches < observations else 0)
    lr = max(0, 2 * (loss_term + no_loss_term))
    return math.erfc(math.sqrt(lr / 2))


def validate_history(historical, window):
    """Input returns must be chronological, with no missing observations."""
    if not isinstance(window, (int, np.integer)) or window < 2:
        raise ValueError("Window must be an integer of at least two observations")
    if isinstance(historical, pd.Series):
        if not historical.index.is_unique or not historical.index.is_monotonic_increasing:
            raise ValueError("Historical index must be unique and chronological")
    arr = np.asarray(historical, dtype=float)
    if arr.ndim != 1 or not np.isfinite(arr).all():
        raise ValueError("Historical returns must be a finite one-dimensional array")
    if len(arr) <= window:
        raise ValueError("Insufficient historical data")
    return arr


def run_basic_backtest(historical, window=252, initial_value=10000):
    historical = validate_history(historical, window)
    if not np.isfinite(initial_value) or initial_value <= 0:
        raise ValueError("Initial value must be positive and finite")
    results = []
    observations = len(historical) - window
    for confidence in [95, 99]:
        normal_breaches = historical_breaches = 0
        z = NormalDist().inv_cdf(confidence / 100)
        for i in range(window, len(historical)):
            past = historical[i - window:i]
            normal_var = initial_value * (z * np.std(past, ddof=1) - np.mean(past))
            historical_var = np.percentile(-initial_value * past, confidence, method="linear")
            actual_loss = -initial_value * historical[i]
            normal_breaches += int(actual_loss > normal_var)
            historical_breaches += int(actual_loss > historical_var)
        expected_rate = (100 - confidence) / 100
        for name, breaches in [("Normal", normal_breaches), ("Historical", historical_breaches)]:
            p = kupiec_test(breaches, observations, expected_rate)
            results.append({"Model": name, "Confidence": confidence,
                            "Observations": observations, "Breaches": breaches,
                            "Expected (%)": expected_rate * 100,
                            "Observed (%)": breaches / observations * 100,
                            "P-value": p, "Verdict": "REJECTED" if p < .05 else "NOT REJECTED"})
    return pd.DataFrame(results)


if __name__ == "__main__":
    from market_data import returns
    historical = returns.sort_index()[["SPY", "QQQ"]] @ np.array([.5, .5])
    print("\n--- STATISTICAL MODEL VALIDATION ---")
    print(run_basic_backtest(historical).to_string(index=False))
