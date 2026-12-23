
from numbers import Integral

import numpy as np

from risk_metrics import calculate_risk as portfolio_risk


def positive_integer(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or value < 1
    ):
        raise ValueError(f"{name} must be a positive integer.")

    return int(value)


def validate_returns(returns):
    returns = np.asarray(returns, dtype=float)

    if (
        returns.ndim != 2
        or returns.size == 0
        or not np.isfinite(returns).all()
    ):
        raise ValueError(
            "Returns must be a nonempty finite 2D array."
        )

    if np.any(returns <= -1):
        raise ValueError(
            "Simple returns must be greater than -100%."
        )

    return returns


def student_t_scale(volatility, df):
    volatility = float(volatility)
    df = float(df)

    if not np.isfinite(volatility) or volatility < 0:
        raise ValueError("Volatility must be nonnegative.")

    if not np.isfinite(df) or df <= 2:
        raise ValueError(
            "Degrees of freedom must exceed 2."
        )

    return volatility * np.sqrt((df - 2) / df)


def simulate_models(
    daily_return=0.0003,
    daily_volatility=0.01,
    trading_days=252,
    num_simulations=5000,
    df=5,
    seed=42,
):
    trading_days = positive_integer(
        trading_days, "Trading days"
    )

    num_simulations = positive_integer(
        num_simulations, "Simulation count"
    )

    daily_return = float(daily_return)
    daily_volatility = float(daily_volatility)

    if not np.isfinite(daily_return) or daily_return <= -1:
        raise ValueError("Invalid expected simple return.")

    scale = student_t_scale(daily_volatility, df)

    shape = (num_simulations, trading_days)

    normal_seed, student_seed = (
        np.random.SeedSequence(seed).spawn(2)
    )

    normal_rng = np.random.default_rng(normal_seed)
    student_rng = np.random.default_rng(student_seed)

    normal_returns = normal_rng.normal(
        daily_return,
        daily_volatility,
        size=shape,
    )

    t_returns = (
        daily_return
        + scale * student_rng.standard_t(df, size=shape)
    )

    return (
        validate_returns(normal_returns),
        validate_returns(t_returns),
    )


def calculate_risk(
    returns,
    days,
    confidence,
    initial_value=10000,
):
    returns = validate_returns(returns)
    days = positive_integer(days, "Horizon")
    initial_value = float(initial_value)

    if days > returns.shape[1]:
        raise ValueError(
            "Horizon exceeds available simulation days."
        )

    if not np.isfinite(initial_value) or initial_value <= 0:
        raise ValueError(
            "Initial portfolio value must be positive and finite."
        )

    final_values = initial_value * np.prod(
        1 + returns[:, :days],
        axis=1,
    )

    metrics = portfolio_risk(
        initial_value,
        final_values,
        confidence,
    )

    return (
        float(metrics["value_at_risk"]),
        float(metrics["expected_shortfall"]),
    )


def relative_difference(normal_value, t_value):
    if normal_value <= 0:
        return None

    return (
        (t_value - normal_value) / normal_value
    ) * 100


def audit_risk(metric, normal_value, t_value):
    difference = relative_difference(normal_value, t_value)

    if difference is None:
        print(f"{metric}: Relative comparison unavailable")
    else:
        print(f"{metric}: {difference:+.2f}% difference")


def main():
    normal_returns, t_returns = simulate_models()

    for days in (1, 21, 252):
        for confidence in (95, 99):

            normal_var, normal_es = calculate_risk(
                normal_returns, days, confidence
            )

            t_var, t_es = calculate_risk(
                t_returns, days, confidence
            )

            print(f"\nHorizon: {days} trading days")
            print(f"Confidence: {confidence}%")

            print(f"Normal VaR: ${normal_var:,.2f}")
            print(f"Student-t VaR: ${t_var:,.2f}")
            print(f"Normal ES: ${normal_es:,.2f}")
            print(f"Student-t ES: ${t_es:,.2f}")

            audit_risk("VaR", normal_var, t_var)
            audit_risk(
                "Expected Shortfall", normal_es, t_es
            )


if __name__ == "__main__":
    main()
