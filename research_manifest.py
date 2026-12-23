"""Reproducible research experiment metadata."""

import hashlib
import json
import platform
from pathlib import Path
from importlib.metadata import version


def sha256_file(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def build_manifest(
    historical_path,
    forecast_path,
    common_sample_size,
    volatility_windows=(10, 20, 40),
    calibration_windows=(63, 126, 252),
):
    if common_sample_size <= 0:
        raise ValueError("Invalid common sample size")

    return {
        "experiment": "AXIOM regime sensitivity",
        "schema_version": 1,
        "portfolio": {
            "SPY": 0.5,
            "QQQ": 0.5,
        },
        "parameters": {
            "volatility_windows": list(volatility_windows),
            "calibration_windows": list(calibration_windows),
            "annualization": 252,
            "lower_quantile": 1 / 3,
            "upper_quantile": 2 / 3,
            "baseline_volatility_window": 20,
            "baseline_calibration_window": 126,
            "common_sample_size": int(common_sample_size),
            "forecast_refitting": False,
        },
        "data": {
            "historical_returns_sha256":
                sha256_file(historical_path),
            "forecasts_sha256":
                sha256_file(forecast_path),
        },
        "software": {
            "python": platform.python_version(),
            **{
                package: version(package)
                for package in [
                    "numpy", "pandas", "scipy",
                    "statsmodels", "arch", "streamlit",
                ]
            },
        },
        "limitations": [
            "Historical benchmark is sample-specific.",
            "Configurations are not independent experiments.",
            "Regime-specific rankings are descriptive.",
            "Underlying forecasts are not refitted.",
            "Private historical data is required.",
            "Not a production financial risk certification.",
        ],
    }


def write_manifest(manifest, destination):
    Path(destination).write_text(
        json.dumps(
            manifest,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    manifest = build_manifest(
        "data_private/benchmark-20261204-153125/"
        "historical_returns.csv",
        "advanced_backtest_forecasts.csv",
        common_sample_size=962,
    )

    write_manifest(
        manifest,
        "research_manifest.json",
    )

    print(json.dumps(manifest, indent=2))
    print("\nResearch manifest generated.")
