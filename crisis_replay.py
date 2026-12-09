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

def run_crisis_replay():
    capital = 10000
    weights = np.array([0.5, 0.5])

    prices = yf.download(
        ["SPY", "QQQ"],
        start="2006-01-01",
        end="2026-01-01",
        auto_adjust=True,
        progress=False,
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

    results = []
    paths = []

    for name, start, end in crises:
        daily = portfolio.loc[start:end]

        if len(daily) < 10:
            raise ValueError(f"Insufficient data: {name}")

        values = capital * (1 + daily).cumprod()

        baseline = prices.index[prices.index < daily.index[0]][-1]

        values = pd.concat([pd.Series([capital], index=[baseline]), values])

        peak = values.cummax()

        drawdown = (values / peak - 1) * 100
        underwater = drawdown.iloc[1:] < 0
        underwater_days = underwater.sum()
        time_underwater_pct = underwater.mean() * 100
        episodes = calculate_recovery_episodes(drawdown)

        deepest_episode = min(
            episodes,
            key=lambda ep: drawdown.loc[ep["Trough"]],
            default=None
        )
        results.append(
            {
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
                "Worst Daily Return (%)": daily.min() * 100,
                "Daily Volatility (%)": daily.std() * 100,
            }
        )

        paths.append(
            pd.DataFrame(
                {
                    "Date": values.index,
                    "Crisis": name,
                    "Portfolio Value ($)": values.to_numpy(),
                    "Drawdown (%)": drawdown.to_numpy(),
                }
            )
        )

        print(f"Completed crisis replay: {name}")

    return pd.DataFrame(results), pd.concat(paths, ignore_index=True)


if __name__ == "__main__":
    print("\n--- AXIOM HISTORICAL CRISIS REPLAY ---")

    results, paths = run_crisis_replay()

    numeric_cols = results.select_dtypes(include="number").columns
    display_results = results.copy()
    display_results[numeric_cols] = display_results[numeric_cols].round(2)

    print(display_results.to_string(index=False))

    results.to_csv("crisis_replay_results.csv", index=False)

    paths.to_csv("crisis_replay_paths.csv", index=False)

    print("\nCrisis replay results saved successfully.")
