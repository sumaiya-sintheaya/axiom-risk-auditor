import numpy as np

from scipy.stats import norm, t
from risk_metrics import empirical_expected_shortfall


def validate_inputs(mu, sigma, confidence):
    mu = float(mu)
    sigma = float(sigma)
    confidence = float(confidence)

    if not np.isfinite([mu, sigma, confidence]).all():
        raise ValueError("Inputs must be finite")

    if sigma < 0:
        raise ValueError("Volatility cannot be negative")

    if not 0 < confidence < 100:
        raise ValueError("Invalid confidence level")

    return mu, sigma, (100 - confidence) / 100


def normal_expected_shortfall(mu, sigma, confidence=95):
    mu, sigma, alpha = validate_inputs(
        mu, sigma, confidence
    )

    z = norm.isf(alpha)

    return float(
        -mu + sigma * norm.pdf(z) / alpha
    )


def student_t_expected_shortfall(
    mu, sigma, df=5, confidence=95
):
    mu, sigma, alpha = validate_inputs(
        mu, sigma, confidence
    )

    df = float(df)

    if not np.isfinite(df) or df <= 2:
        raise ValueError(
            "Degrees of freedom must exceed two"
        )

    scale = sigma * np.sqrt((df - 2) / df)

    q = t.isf(alpha, df)

    tail_mean = (
        t.pdf(q, df) / alpha
        * (df + q**2) / (df - 1)
    )

    return float(-mu + scale * tail_mean)


def historical_expected_shortfall(
    returns, confidence=95
):
    losses = -np.asarray(returns, dtype=float)

    return empirical_expected_shortfall(
        losses, confidence
    )