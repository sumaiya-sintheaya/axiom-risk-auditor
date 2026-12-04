import numpy as np

initial_investment = 10000
daily_return = 0.0003
daily_volatility = 0.01
trading_days = 252
num_simulations = 5000

shape = (num_simulations, trading_days)

# Model 1: Normal distribution

rng = np.random.default_rng(42)

normal_returns = rng.normal(
    daily_return,
    daily_volatility,
    size=shape
)

# Model 2: Student's t-distribution

rng = np.random.default_rng(42)

df = 5

adjusted_scale = daily_volatility * np.sqrt((df - 2) / df)

t_returns = daily_return + adjusted_scale * rng.standard_t(
    df, size=shape
)

# Risk analysis function

def analyze_risk(name, returns):
    if np.any(returns <= -1):
        raise ValueError("Invalid simple return detected.")

    final_values = initial_investment * np.prod(
        1 + returns, axis=1
    )

    losses = initial_investment - final_values

    var_95 = np.percentile(losses, 95)

    expected_shortfall = np.mean(
        np.sort(losses)[-250:]
    )

    extreme_returns = np.mean(
        np.abs(returns - daily_return) > 3 * daily_volatility
    ) * 100

    print(f"\n--- {name} ---")
    print(f"95% VaR: ${var_95:,.2f}")
    print(f"Expected Shortfall: ${expected_shortfall:,.2f}")
    print(f"Extreme daily returns: {extreme_returns:.3f}%")

analyze_risk("NORMAL MODEL", normal_returns)
analyze_risk("STUDENT T MODEL", t_returns)
import numpy as np

initial_investment = 10000
daily_return = 0.0003
daily_volatility = 0.01
trading_days = 252
num_simulations = 5000

shape = (num_simulations, trading_days)

# Model 1: Normal distribution

rng = np.random.default_rng(42)

normal_returns = rng.normal(
    daily_return,
    daily_volatility,
    size=shape
)

# Model 2: Student's t-distribution

rng = np.random.default_rng(42)

df = 5

adjusted_scale = daily_volatility * np.sqrt((df - 2) / df)

t_returns = daily_return + adjusted_scale * rng.standard_t(
    df, size=shape
)

# Risk analysis function

def analyze_risk(name, returns):
    if np.any(returns <= -1):
        raise ValueError("Invalid simple return detected.")

    final_values = initial_investment * np.prod(
        1 + returns, axis=1
    )

    losses = initial_investment - final_values

    var_95 = np.percentile(losses, 95)

    expected_shortfall = np.mean(
        np.sort(losses)[-250:]
    )

    extreme_returns = np.mean(
        np.abs(returns - daily_return) > 3 * daily_volatility
    ) * 100

    print(f"\n--- {name} ---")
    print(f"95% VaR: ${var_95:,.2f}")
    print(f"Expected Shortfall: ${expected_shortfall:,.2f}")
    print(f"Extreme daily returns: {extreme_returns:.3f}%")

analyze_risk("NORMAL MODEL", normal_returns)
analyze_risk("STUDENT T MODEL", t_returns)
# Risk sensitivity analysis

def calculate_risk(returns, days, confidence):
    values = initial_investment * np.prod(
        1 + returns[:, :days], axis=1
    )

    losses = initial_investment - values

    var = np.percentile(losses, confidence)

    tail_count = len(losses) * (100 - confidence) // 100

    es = np.mean(np.sort(losses)[-tail_count:])

    return var, es


print("\n--- RISK SENSITIVITY ANALYSIS ---")

for days in [1, 21, 252]:
    for confidence in [95, 99]:

        normal_var, normal_es = calculate_risk(
            normal_returns, days, confidence
        )

        t_var, t_es = calculate_risk(
            t_returns, days, confidence
        )

        print(f"\nHorizon: {days} trading days")
        print(f"Confidence level: {confidence}%")

        print(f"Normal VaR: ${normal_var:,.2f}")
        print(f"Student T VaR: ${t_var:,.2f}")

        print(f"Normal ES: ${normal_es:,.2f}")
        print(f"Student T ES: ${t_es:,.2f}")
        # Automated risk auditing

        def audit_risk(metric, normal_value, t_value):

            if normal_value <= 0:
                print(f"{metric}: Relative comparison unavailable")
                return

            difference = (
                (t_value - normal_value) / normal_value
            ) * 100

            magnitude = abs(difference)

            if magnitude >= 25:
                status = "CRITICAL"
            elif magnitude >= 10:
                status = "HIGH"
            elif magnitude >= 5:
                status = "MODERATE"
            else:
                status = "LOW"

            print(f"{metric}: {difference:+.2f}% | {status}")


        print("\n--- AUTOMATED RISK AUDIT ---")

        for days in [1, 21, 252]:
            for confidence in [95, 99]:

                normal_var, normal_es = calculate_risk(
                    normal_returns, days, confidence
                )

                t_var, t_es = calculate_risk(
                    t_returns, days, confidence
                )

                print(f"\nHorizon: {days} trading days")
                print(f"Confidence: {confidence}%")

                audit_risk("VaR", normal_var, t_var)
                audit_risk("Expected Shortfall", normal_es, t_es)