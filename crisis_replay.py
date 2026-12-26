import numpy as np
import pandas as pd
import yfinance as yf


def calculate_recovery_episodes(drawdown):
    episodes = []
    peak_pos = 0
    trough_pos = None

    for i, dd in enumerate(drawdown):
        if dd < 0:
            if trough_pos is None or dd < drawdown.iloc[trough_pos]:
                trough_pos = i
        else:
            if trough_pos is not None:
                episodes.append({
                    "Peak": drawdown.index[peak_pos],
                    "Trough": drawdown.index[trough_pos],
                    "Recovery": drawdown.index[i],
                    "Peak-to-Recovery": i - peak_pos,
                    "Trough-to-Recovery": i - trough_pos,
                    "Status": "Recovered",
                })
                trough_pos = None
            peak_pos = i

    if trough_pos is not None:
        episodes.append({
            "Peak": drawdown.index[peak_pos],
            "Trough": drawdown.index[trough_pos],
            "Recovery": None,
            "Peak-to-Recovery": None,
            "Trough-to-Recovery": None,
            "Status": "Ongoing",
        })
    return episodes


def calculate_time_underwater(drawdown):
    """Count below-peak trading observations, excluding the initial baseline."""
    if len(drawdown) < 2 or drawdown.isna().any() or drawdown.iloc[0] != 0:
        raise ValueError("Drawdown requires a zero baseline and valid trading observations")
    underwater = drawdown.iloc[1:] < 0
    return int(underwater.sum()), float(underwater.mean() * 100)


def calculate_recovery_followup(episode, values, future_returns):
    if episode is None:
        return {
            "Follow-up Recovery Date": None,
            "Follow-up Peak-to-Recovery": None,
            "Follow-up Crisis Trough-to-Recovery": None,
            "Elapsed Since Peak": None,
            "Follow-up Status": "No Drawdown",
        }

    future_values = values.iloc[-1] * (1 + future_returns).cumprod()
    extended = pd.concat([values, future_values])
    peak_pos = extended.index.get_loc(episode["Peak"])
    trough_pos = extended.index.get_loc(episode["Trough"])

    if episode["Recovery"] is not None:
        recovery_pos = extended.index.get_loc(episode["Recovery"])
    else:
        later = extended.iloc[len(values):]
        recovered = later[later >= extended.iloc[peak_pos]]
        recovery_pos = (
            extended.index.get_loc(recovered.index[0])
            if not recovered.empty else None
        )

    if recovery_pos is None:
        status = "Ongoing"
    elif recovery_pos < len(values):
        status = "Recovered within crisis"
    else:
        status = "Recovered after crisis"

    return {
        "Follow-up Recovery Date": extended.index[recovery_pos] if recovery_pos is not None else None,
        "Follow-up Peak-to-Recovery": recovery_pos - peak_pos if recovery_pos is not None else None,
        "Follow-up Crisis Trough-to-Recovery": recovery_pos - trough_pos if recovery_pos is not None else None,
        "Elapsed Since Peak": (recovery_pos if recovery_pos is not None else len(extended) - 1) - peak_pos,
        "Follow-up Status": status,
    }


RECOVERY_PATH_COLUMNS = [
    "Date", "Crisis", "Portfolio Value ($)", "Episode Peak ($)",
    "Return from Episode Peak (%)", "Phase",
]


def build_recovery_path(name, episode, values, future_returns, followup):
    """Return the selected episode from its peak through recovery or censoring."""
    if episode is None:
        return pd.DataFrame(columns=RECOVERY_PATH_COLUMNS)
    extended = pd.concat([values, values.iloc[-1] * (1 + future_returns).cumprod()])
    start = extended.index.get_loc(episode["Peak"])
    recovery_date = followup["Follow-up Recovery Date"]
    stop = extended.index.get_loc(recovery_date) + 1 if recovery_date is not None else len(extended)
    path = extended.iloc[start:stop]
    peak_value = extended.iloc[start]
    return pd.DataFrame({
        "Date": path.index,
        "Crisis": name,
        "Portfolio Value ($)": path.to_numpy(),
        "Episode Peak ($)": peak_value,
        "Return from Episode Peak (%)": (path.to_numpy() / peak_value - 1) * 100,
        "Phase": np.where(path.index <= values.index[-1], "Crisis window", "Post-crisis"),
    })


def run_crisis_replay(include_recovery_paths=False):
    capital = 10000
    weights = np.array([0.5, 0.5])
    prices = yf.download(
        ["SPY", "QQQ"], start="2006-01-01", end="2026-01-01",
        auto_adjust=True, progress=False,
    )["Close"]
    prices = prices[["SPY", "QQQ"]].sort_index().dropna()
    if prices.empty:
        raise ValueError("Historical data unavailable")
    returns = prices.pct_change().dropna()
    portfolio = returns @ weights
    crises = [
        ("2008 Financial Crisis", "2008-01-01", "2008-12-31"),
        ("2020 COVID Crash", "2020-02-20", "2020-03-23"),
        ("2022 Market Downturn", "2022-01-01", "2022-12-31"),
    ]
    return _replay_portfolio(portfolio, crises, prices.index, capital, include_recovery_paths)


def replay_authorized_returns(returns, windows):
    """Run the existing replay/recovery mathematics on supplied returns only.

    Windows are (label, start position inclusive, stop position exclusive).
    This function never retrieves external data.
    """
    portfolio = returns.iloc[:, :2].mean(axis=1)
    crises = [(name, portfolio.index[start], portfolio.index[stop - 1])
              for name, start, stop in windows]
    return _replay_portfolio(portfolio, crises, portfolio.index, 10000, True)


def _replay_portfolio(portfolio, crises, baseline_index, capital, include_recovery_paths):
    results = []
    paths = []
    recovery_paths = []
    for name, start, end in crises:
        daily = portfolio.loc[start:end]
        if len(daily) < 10:
            raise ValueError(f"Insufficient data: {name}")
        values = capital * (1 + daily).cumprod()
        baseline = baseline_index[baseline_index < daily.index[0]][-1]
        values = pd.concat([pd.Series([capital], index=[baseline]), values])
        peak = values.cummax()
        drawdown = (values / peak - 1) * 100
        underwater_days, time_underwater_pct = calculate_time_underwater(drawdown)
        episodes = calculate_recovery_episodes(drawdown)
        deepest_episode = min(
            episodes, key=lambda ep: drawdown.loc[ep["Trough"]], default=None
        )
        future_returns = portfolio.loc[portfolio.index > daily.index[-1]]
        followup = calculate_recovery_followup(deepest_episode, values, future_returns)
        results.append({
            "Crisis": name,
            "Trading Days": len(daily),
            "Starting Capital ($)": capital,
            "Final Value ($)": values.iloc[-1],
            "Total Return (%)": (values.iloc[-1] / capital - 1) * 100,
            "Maximum Drawdown (%)": drawdown.min(),
            "Underwater Days": int(underwater_days),
            "Time Underwater (%)": time_underwater_pct,
            "Drawdown Episodes": len(episodes),
            "Peak Date": deepest_episode["Peak"] if deepest_episode else None,
            "Trough Date": deepest_episode["Trough"] if deepest_episode else None,
            "Recovery Date": deepest_episode["Recovery"] if deepest_episode else None,
            "Peak-to-Recovery": deepest_episode["Peak-to-Recovery"] if deepest_episode else None,
            "Trough-to-Recovery": deepest_episode["Trough-to-Recovery"] if deepest_episode else None,
            "Recovery Status": deepest_episode["Status"] if deepest_episode else "No Drawdown",
            **followup,
            "Worst Daily Return (%)": daily.min() * 100,
            "Daily Volatility (%)": daily.std() * 100,
        })
        paths.append(pd.DataFrame({
            "Date": values.index, "Crisis": name,
            "Portfolio Value ($)": values.to_numpy(),
            "Drawdown (%)": drawdown.to_numpy(),
        }))
        if include_recovery_paths:
            recovery_paths.append(build_recovery_path(name, deepest_episode, values, future_returns, followup))
        print(f"Completed crisis replay: {name}")

    result_df = pd.DataFrame(results)
    path_df = pd.concat(paths, ignore_index=True)
    if include_recovery_paths:
        nonempty = [p for p in recovery_paths if not p.empty]
        recovery_df = pd.concat(nonempty, ignore_index=True) if nonempty else pd.DataFrame(columns=RECOVERY_PATH_COLUMNS)
        return result_df, path_df, recovery_df
    return result_df, path_df


if __name__ == "__main__":
    print("\n--- AXIOM HISTORICAL CRISIS REPLAY ---")
    results, paths, recovery_paths = run_crisis_replay(include_recovery_paths=True)
    numeric_cols = results.select_dtypes(include="number").columns
    display_results = results.copy()
    display_results[numeric_cols] = display_results[numeric_cols].round(2)
    print(display_results.to_string(index=False))
    results.to_csv("crisis_replay_results.csv", index=False)
    paths.to_csv("crisis_replay_paths.csv", index=False)
    recovery_paths.to_csv("crisis_recovery_paths.csv", index=False)
    print("\nCrisis replay results saved successfully.")
