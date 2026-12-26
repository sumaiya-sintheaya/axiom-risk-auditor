"""Generate a deterministic synthetic-risk explorer from AXIOM's numerical engines.

No market data, network requests, GARCH fits or private inputs are used.
The browser displays precomputed scenarios rather than fitting models live.
"""
from pathlib import Path
import base64
import hashlib
import json
import platform

import numpy as np
import pandas as pd

from backtest import run_basic_backtest
from model_comparison import simulate_models
from risk_metrics import calculate_risk

ROOT = Path(__file__).resolve().parents[1]
SEED = 90417
N_DAYS = 600
N_PATHS = 5000
CAPITAL = 10000
WEIGHTS = (0, 25, 50, 75, 100)
HORIZONS = (1, 21, 63)
CONFIDENCES = (95, 99)
MODELS = ("Gaussian", "Historical bootstrap", "Student-t (df=5)")


def synthetic_assets():
    """Two fictional assets with a shared factor and a deliberately stressed period."""
    rng = np.random.default_rng(SEED)
    common = rng.normal(size=N_DAYS)
    independent = rng.normal(size=N_DAYS)
    scale = np.ones(N_DAYS)
    scale[300:390] = 2.4
    a = 0.00025 + 0.008 * scale * common
    b = 0.00040 + 0.013 * scale * (0.65 * common + np.sqrt(1 - 0.65**2) * independent)
    returns = np.column_stack((a, b))
    if (returns <= -1).any():
        raise AssertionError("Invalid synthetic simple return")
    return returns


def portfolio(weight, data=None):
    if weight not in WEIGHTS:
        raise ValueError("Unsupported fictional asset weight")
    values = synthetic_assets() if data is None else np.asarray(data)
    return values @ np.array([weight / 100, 1 - weight / 100])


def path_statistics(returns):
    """Compute synthetic realized drawdown with the initial 1.0 baseline included."""
    values = np.concatenate(([1.0], np.cumprod(1 + returns)))
    drawdown = values / np.maximum.accumulate(values) - 1.0
    return {
        "drawdown": (drawdown * 100).tolist(),
        "max_drawdown": float(drawdown.min() * 100),
        "underwater_days": int((drawdown[1:] < 0).sum()),
    }


def results():
    data = synthetic_assets()
    scenarios = {}
    for weight in WEIGHTS:
        hist = portfolio(weight, data)
        mu, sigma = float(hist.mean()), float(hist.std(ddof=1))
        normal, student = simulate_models(
            daily_return=mu, daily_volatility=sigma, trading_days=max(HORIZONS),
            num_simulations=N_PATHS, seed=SEED + weight,
        )
        rng = np.random.default_rng(SEED + weight + 1000)
        bootstrap = rng.choice(hist, (N_PATHS, max(HORIZONS)), replace=True)
        simulations = dict(zip(MODELS, (normal, bootstrap, student)))
        sample = {
            "mean_pct": mu * 100,
            "volatility_pct": sigma * 100,
            "backtest": run_basic_backtest(hist, window=252, initial_value=CAPITAL).to_dict("records"),
            **path_statistics(hist),
            "horizons": {},
        }
        for days in HORIZONS:
            terminal = {name: CAPITAL * np.prod(1 + paths[:, :days], axis=1) for name, paths in simulations.items()}
            # Shared bin edges for honest model comparisons, including all outcomes.
            all_values = np.concatenate(list(terminal.values()))
            bins = np.linspace(all_values.min(), all_values.max(), 41)
            models = {}
            for name, values in terminal.items():
                counts, _ = np.histogram(values, bins=bins)
                metrics = {}
                for confidence in CONFIDENCES:
                    m = calculate_risk(CAPITAL, values, confidence)
                    metrics[str(confidence)] = {k: float(v) for k, v in m.items()}
                models[name] = {"histogram": counts.tolist(), "metrics": metrics}
            sample["horizons"][str(days)] = {"bins": bins.tolist(), "models": models}
        scenarios[str(weight)] = sample
    return {
        "schema_version": 1,
        "source_archive_revision": "eb1d9bb7c45baa54ee1881226ed746739b14e099",
        "seed": SEED,
        "n_days": N_DAYS,
        "n_paths": N_PATHS,
        "base_capital": CAPITAL,
        "models": list(MODELS),
        "weights": list(WEIGHTS),
        "horizons": list(HORIZONS),
        "confidences": list(CONFIDENCES),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "scenarios": scenarios,
    }


def main():
    output = ROOT / "public-demo"
    payload = json.dumps(results(), separators=(",", ":"), allow_nan=False)
    template = (output / "template.html").read_text(encoding="utf-8")
    artwork = base64.b64encode((ROOT / "AXIOM_Social_Preview.jpg").read_bytes()).decode("ascii")
    assert template.count("__AXIOM_DATA__") == template.count("__AXIOM_ARTWORK__") == 1
    html = template.replace("__AXIOM_DATA__", payload).replace("__AXIOM_ARTWORK__", artwork)
    (output / "index.html").write_text(html, encoding="utf-8")
    (output / "scenarios.json").write_text(payload + "\n", encoding="utf-8")
    print("Scenarios SHA-256:", hashlib.sha256((payload + "\n").encode()).hexdigest())
    print("Generated", output / "index.html")


if __name__ == "__main__":
    main()
