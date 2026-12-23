"""Historical volatility dependence diagnostics."""

import numpy as np
import pandas as pd

from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf


def diagnose_volatility(
    returns,
    lags=(5, 10, 20),
    significance=0.05,
):
    """Evaluate serial dependence in returns and squared returns."""

    values = np.asarray(returns, dtype=float)

    if (
        values.ndim != 1
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid historical returns")

    lags = tuple(lags)

    if not lags or any(
        not isinstance(lag, (int, np.integer))
        or lag <= 0
        for lag in lags
    ):
        raise ValueError("Invalid diagnostic lags")

    if len(set(lags)) != len(lags):
        raise ValueError("Duplicate diagnostic lags")

    if len(values) <= 5 * max(lags):
        raise ValueError("Insufficient diagnostic history")

    if not 0 < significance < 1:
        raise ValueError("Invalid significance level")

    centered = values - values.mean()

    transformed = {
        "Returns": centered,
        "Squared Returns": centered ** 2,
        "Absolute Returns": np.abs(centered),
    }

    tests = []
    correlations = []

    for name, series in transformed.items():

        if (
            not np.isfinite(series).all()
            or np.var(series) <= 0
        ):
            raise ValueError(
                f"Degenerate diagnostic series: {name}"
            )

        autocorrelations = acf(
            series,
            nlags=max(lags),
            fft=True,
        )

        for lag in range(1, max(lags) + 1):
            correlations.append({
                "Series": name,
                "Lag": lag,
                "Autocorrelation":
                    autocorrelations[lag],
            })

        result = acorr_ljungbox(
            series,
            lags=sorted(lags),
            return_df=True,
        )

        for lag, row in result.iterrows():
            pvalue = float(row["lb_pvalue"])

            tests.append({
                "Series": name,
                "Lag": int(lag),
                "Observations": len(values),
                "Ljung-Box Statistic":
                    float(row["lb_stat"]),
                "P-value": pvalue,
            })

    summary = pd.DataFrame(tests)

    from statsmodels.stats.multitest import multipletests

    summary["Holm P-value"] = multipletests(
        summary["P-value"],
        alpha=significance,
        method="holm",
    )[1]

    summary["Verdict"] = np.where(
        summary["Holm P-value"] < significance,
        "REJECT NO AUTOCORRELATION",
        "DO NOT REJECT",
    )

    return summary, pd.DataFrame(correlations)
