"""Run a deterministic, offline AXIOM risk-engine example from the repository root."""
import json
from risk_metrics import calculate_risk


def main():
    # Five equally weighted, deliberately constructed one-period outcomes.
    # These are not historical prices or model forecasts.
    results = calculate_risk(10_000, [8000, 9000, 10000, 11000, 12000], 80)
    expected = {"average_value": 10000.0, "probability_of_loss": 40.0,
                "value_at_risk": 1200.0, "expected_shortfall": 2000.0}
    for key, value in expected.items():
        if abs(float(results[key]) - value) > 1e-8:
            raise AssertionError(f"{key}: expected {value}, got {results[key]}")
    print(json.dumps({k: float(results[k]) for k in expected}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
