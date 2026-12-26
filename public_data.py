"""Data boundary for the full public Streamlit research dashboard.

No network requests, private benchmark paths, or shared upload storage.
"""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import csv
import re

import numpy as np
import pandas as pd

DEMO_SEED = 90417
DEMO_ASSETS = ("DEMO_A", "DEMO_B", "DEMO_C", "DEMO_D")
MIN_ROWS = 350
MAX_ROWS = 6000
MAX_BACKTEST_ROWS = 756
MAX_UPLOAD_BYTES = 2_000_000


def demo_returns():
    """Construct four fictional, correlated return series, not market data."""
    rng = np.random.default_rng(DEMO_SEED)
    n = 756
    shocks = rng.standard_t(7, (n, 5)) * np.sqrt(5 / 7)
    exposure = np.array([0.72, 0.86, 0.25, -0.15])
    scale = np.array([0.009, 0.012, 0.008, 0.006])
    innovations = shocks[:, :1] * exposure + shocks[:, 1:] * np.sqrt(1 - exposure**2)
    # Deliberate fictional stress periods and gradual recovery; dates are only an index.
    regime = np.ones(n)
    regime[170:230] = 1.7
    regime[420:490] = 1.9
    regime[630:670] = 1.5
    trend = np.full(n, 0.00035)
    trend[170:205] = -0.0025
    trend[420:455] = -0.0035
    trend[630:650] = -0.002
    ret = innovations * regime[:, None] * scale + trend[:, None] * exposure + 0.0001
    return pd.DataFrame(ret, columns=DEMO_ASSETS,
                        index=pd.bdate_range("2000-01-03", periods=n, name="Date"))


def parse_authorized_returns(content: bytes) -> pd.DataFrame:
    """Read aligned decimal daily returns from a user-authorized CSV, in memory."""
    if not isinstance(content, bytes) or not 0 < len(content) <= MAX_UPLOAD_BYTES:
        raise ValueError("CSV must be nonempty and at most 2 MB.")
    try:
        header = next(csv.reader(BytesIO(content).readline().decode("utf-8-sig").splitlines()))
    except (UnicodeDecodeError, StopIteration, csv.Error):
        raise ValueError("CSV must be UTF-8 with a Date column and asset headers.") from None
    if not header or header[0] != "Date" or not 3 <= len(header) <= 9:
        raise ValueError("Use Date followed by 2–8 asset columns.")
    assets = header[1:]
    if len(set(assets)) != len(assets) or any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,23}", x) or x == "Date" for x in assets):
        raise ValueError("Use unique asset names (letters, digits, _, . or -; 24 characters maximum).")
    try:
        frame = pd.read_csv(BytesIO(content), dtype={"Date": str}, encoding="utf-8-sig", nrows=MAX_ROWS + 1)
        if list(frame.columns) != header or not isinstance(frame.index, pd.RangeIndex) or not MIN_ROWS <= len(frame) <= MAX_ROWS:
            raise ValueError(f"Provide {MIN_ROWS}–{MAX_ROWS} complete daily observations.")
        dates = frame.pop("Date")
        if not dates.str.fullmatch(r"\d{4}-\d{2}-\d{2}").fillna(False).all():
            raise ValueError("Dates must use YYYY-MM-DD.")
        dates = pd.DatetimeIndex(pd.to_datetime(dates, format="%Y-%m-%d", errors="raise"), name="Date")
        if dates.has_duplicates or not dates.is_monotonic_increasing:
            raise ValueError("Dates must be unique and in increasing order.")
        frame = frame.apply(pd.to_numeric, errors="raise").astype(float)
        values = frame.to_numpy()
        if not np.isfinite(values).all() or (values <= -1).any() or (values > 10).any():
            raise ValueError("Provide finite decimal returns greater than -1 and at most 10; 0.01 means 1%.")
        if (frame.std(ddof=1) <= 0).any():
            raise ValueError("Every asset must have nonzero sample volatility.")
        frame.index = dates
        return frame
    except (UnicodeDecodeError, pd.errors.ParserError, TypeError, OverflowError):
        raise ValueError("Unable to parse the CSV. Check dates, separators and decimal values.") from None


def source_key(content: bytes | None = None) -> str:
    return f"demo-{DEMO_SEED}" if content is None else sha256(content).hexdigest()


def equal_weight_benchmark(returns: pd.DataFrame) -> pd.Series:
    """Fixed two-asset 50/50 benchmark; retains dates for forecast alignment."""
    return returns.iloc[:, :2].mean(axis=1).rename("Benchmark")


def rolling_benchmark(returns: pd.DataFrame) -> pd.Series:
    """Bound interactive rolling GARCH cost; disclose the actual suffix length."""
    return equal_weight_benchmark(returns).tail(MAX_BACKTEST_ROWS)


def replay_windows(returns: pd.DataFrame, synthetic: bool):
    """Three predetermined fictional windows or actual named windows when covered.

    For shorter user samples, use explicitly labelled thirds of the uploaded data.
    Return positions, never infer that an arbitrary period was a real crisis.
    """
    if synthetic:
        return [("Fictional stress 01", 170, 230), ("Fictional stress 02", 420, 490), ("Fictional stress 03", 630, 670)]
    index = returns.index
    known = [("2008 Financial Crisis", "2008-01-01", "2008-12-31"),
             ("2020 COVID Crash", "2020-02-20", "2020-03-23"),
             ("2022 Market Downturn", "2022-01-01", "2022-12-31")]
    results = []
    for label, start, stop in known:
        start, stop = pd.Timestamp(start), pd.Timestamp(stop)
        # Require the entire intended date window, plus a preceding baseline.
        if index[0] < start and index[-1] >= stop:
            left = int(index.searchsorted(start, side="left"))
            right = int(index.searchsorted(stop, side="right"))
            if left > 0 and right - left >= 10:
                results.append((label, left, right))
    if results:
        return results
    bounds = np.linspace(1, len(index), 4, dtype=int)
    return [(f"Uploaded sample window {i+1}", int(bounds[i]), int(bounds[i+1])) for i in range(3)]
