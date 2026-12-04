import numpy as np


def calculate_risk(initial_value, final_values, confidence=95):
    final_values = np.asarray(final_values)
    losses = initial_value - final_values

    average = np.mean(final_values)
    median = np.median(final_values)

    probability_of_loss = np.mean(losses > 0) * 100

    var = np.percentile(losses, confidence)

    tail_count = max(1, int(len(losses) * (100 - confidence) / 100))

    es = np.mean(np.sort(losses)[-tail_count:])

    return {
        "average_value": average,
        "median_value": median,
        "minimum_value": np.min(final_values),
        "maximum_value": np.max(final_values),
        "probability_of_loss": probability_of_loss,
        "value_at_risk": var,
        "expected_shortfall": es,
    }


if __name__ == "__main__":
    test_values = [8000, 9000, 10000, 11000, 12000]

    results = calculate_risk(10000, test_values)

    print("--- RISK ENGINE TEST ---")

    for metric, value in results.items():
        print(f"{metric}: {value:,.2f}")
