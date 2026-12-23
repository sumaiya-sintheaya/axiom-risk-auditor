import numpy as np


def _aligned(*values):
    arrays = [np.asarray(v, dtype=float) for v in values]

    if any(
        a.ndim != 1 or a.size == 0
        or not np.isfinite(a).all()
        for a in arrays
    ):
        raise ValueError("Invalid forecast inputs")

    if any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("Forecast observations must align")

    return arrays


def _confidence(confidence):
    q = float(confidence) / 100

    if not np.isfinite(q) or not 0 < q < 1:
        raise ValueError("Invalid confidence level")

    return q


def quantile_score(losses, var, confidence=95):
    """Quantile loss for upper-tail VaR forecasts."""
    losses, var = _aligned(losses, var)
    q = _confidence(confidence)

    error = losses - var

    return (
        q * np.maximum(error, 0)
        + (1 - q) * np.maximum(-error, 0)
    )


def fz0_score(losses, var, es, confidence=95):
    """Joint VaR-ES score under a positive-loss convention.

    Restricted to positive VaR and ES forecasts.
    Lower average scores indicate better performance.
    """
    losses, var, es = _aligned(losses, var, es)
    alpha = 1 - _confidence(confidence)

    if np.any(var <= 0) or np.any(es < var):
        raise ValueError("FZ0 requires ES >= VaR > 0")

    score = (
        np.maximum(losses - var, 0) / es / alpha
        + var / es
        + np.log(es)
        - 1
    )

    if not np.isfinite(score).all():
        raise ValueError("Nonfinite FZ0 score")

    return score
