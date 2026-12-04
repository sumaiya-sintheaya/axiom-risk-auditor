import numpy as np
import math
from statistics import NormalDist
from market_data import returns


def kupiec_test(breaches, observations, expected_rate):
    observed_rate = breaches / observations

    loss_term = 0
    no_loss_term = 0

    if breaches > 0:
        loss_term = breaches * math.log(observed_rate / expected_rate)

    if breaches < observations:
        no_loss_term = (observations - breaches) * math.log(
            (1 - observed_rate) / (1 - expected_rate)
        )

    lr = max(0, 2 * (loss_term + no_loss_term))

    p_value = math.erfc(math.sqrt(lr / 2))

    return p_value


initial_value = 10000
window = 252

weights = np.array([0.5, 0.5])
portfolio_returns = returns.to_numpy() @ weights

print("\n--- STATISTICAL MODEL VALIDATION ---")

for confidence in [95, 99]:
    normal_breaches = 0
    historical_breaches = 0

    z = NormalDist().inv_cdf(confidence / 100)

    for i in range(window, len(portfolio_returns)):
        past = portfolio_returns[i - window : i]

        normal_var = initial_value * (z * np.std(past, ddof=1) - np.mean(past))

        historical_var = np.percentile(-initial_value * past, confidence)

        actual_loss = -initial_value * portfolio_returns[i]

        normal_breaches += int(actual_loss > normal_var)
        historical_breaches += int(actual_loss > historical_var)

    observations = len(portfolio_returns) - window
    expected_rate = (100 - confidence) / 100

    print(f"\nConfidence: {confidence}%")

    for name, breaches in [
        ("Normal", normal_breaches),
        ("Historical", historical_breaches),
    ]:
        p = kupiec_test(breaches, observations, expected_rate)

        verdict = "REJECTED" if p < 0.05 else "NOT REJECTED"

        print(f"\nModel: {name}")
        print(f"Breaches: {breaches}")
        print(f"Breach rate: {breaches / observations * 100:.2f}%")
        print(f"P-value: {p:.8f}")
        print(f"Coverage verdict: {verdict}")
