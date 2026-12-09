import numpy as np


def _validated_losses(losses, confidence):
    losses = np.asarray(losses, dtype=float)
    if losses.ndim != 1 or losses.size == 0 or not np.isfinite(losses).all():
        raise ValueError("Losses must be a nonempty finite one-dimensional array")
    confidence = float(confidence)
    if not np.isfinite(confidence) or not 0 < confidence < 100:
        raise ValueError("Confidence must be strictly between 0 and 100")
    return losses, confidence


def empirical_expected_shortfall(losses, confidence=95):
    """Mean of exactly the worst (100-confidence)% of equally weighted losses.

    The boundary observation receives fractional weight when necessary.
    Positive losses denote adverse outcomes; negative losses denote gains.
    """
    losses, confidence = _validated_losses(losses, confidence)
    ordered = np.sort(losses)[::-1]
    mass = len(ordered) * ((100 - confidence) / 100)
    whole = int(np.floor(mass))
    if whole >= len(ordered):
        return float(ordered.mean())
    if whole == 0:
        return float(ordered[0])
    fraction = mass - whole
    return float((ordered[:whole].sum() + fraction * ordered[whole]) / mass)


def calculate_risk(initial_value, final_values, confidence=95):
    """Portfolio metrics; VaR uses NumPy's linear sample percentile as before.

    ES uses the empirical quantile integral (fractional boundary weighting),
    which is distinct from the interpolated VaR estimator.
    """
    initial_value = float(initial_value)
    if not np.isfinite(initial_value):
        raise ValueError("Initial value must be finite")
    final_values = np.asarray(final_values, dtype=float)
    losses, confidence = _validated_losses(initial_value - final_values, confidence)
    return {
        "average_value": np.mean(final_values),
        "median_value": np.median(final_values),
        "minimum_value": np.min(final_values),
        "maximum_value": np.max(final_values),
        "probability_of_loss": np.mean(losses > 0) * 100,
        "value_at_risk": np.percentile(losses, confidence, method="linear"),
        "expected_shortfall": empirical_expected_shortfall(losses, confidence),
    }


if __name__ == "__main__":
    results = calculate_risk(10000, [8000, 9000, 10000, 11000, 12000])
    print("--- RISK ENGINE TEST ---")
    for metric, value in results.items():
        print(f"{metric}: {value:,.2f}")
