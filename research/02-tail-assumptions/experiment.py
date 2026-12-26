"""Matched-variance Gaussian versus Student-t analytical losses, no market data."""
from pathlib import Path
import csv
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.stats import norm, t
from model_comparison import student_t_scale
from tail_forecasts import normal_expected_shortfall, student_t_expected_shortfall


def calculate():
    mu, sigma, df = 0.0, 0.01, 5
    scale = student_t_scale(sigma, df)
    rows = []
    for confidence in (95, 99, 99.9):
        q = confidence / 100
        gv, tv = float(sigma * norm.ppf(q) - mu), float(scale * t.ppf(q, df) - mu)
        ge = normal_expected_shortfall(mu, sigma, confidence)
        te = student_t_expected_shortfall(mu, sigma, df, confidence)
        assert np.isclose(float(t.var(df, scale=scale)), sigma ** 2, rtol=1e-12)
        assert ge > gv > 0 and te > tv > 0
        rows.append(dict(confidence_pct=confidence, gaussian_var_pct=100*gv,
                         student_t_var_pct=100*tv, gaussian_es_pct=100*ge,
                         student_t_es_pct=100*te))
    return rows


def main():
    rows = calculate()
    # Validate expected crossing at moderate versus extreme confidence under these assumptions.
    assert rows[0]["student_t_var_pct"] < rows[0]["gaussian_var_pct"]
    assert rows[1]["student_t_var_pct"] > rows[1]["gaussian_var_pct"]
    with Path(__file__).with_name("results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
