"""Render the measured values in results.csv; run after experiment.py."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
with (root / "results.csv").open() as f:
    rows = list(csv.DictReader(f))
x = np.arange(len(rows))
fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4), facecolor="#F7F7F2")
for ax, metric, title in zip(axes, ("var", "es"), ("Value at Risk", "Expected Shortfall")):
    for offset, label, color, prefix in [(-.18, "Gaussian", "#345F74", "gaussian"), (.18, "Student-t (df=5)", "#B47C38", "student_t")]:
        values = [float(row[f"{prefix}_{metric}_pct"]) for row in rows]
        bars = ax.bar(x+offset, values, width=.33, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=3)
    ax.set_title(title, loc="left", fontweight="bold", color="#101827")
    ax.set_xticks(x, [f'{row["confidence_pct"]}%' for row in rows])
    ax.set_xlabel("Confidence level")
    ax.set_ylabel("Loss (% of capital)")
    ax.set_ylim(0, 7.6)
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.set_facecolor("#F7F7F2")
axes[0].legend(loc="upper left", frameon=False)
fig.suptitle("Same volatility. Different extreme tails.", x=.075, y=.96, ha="left", fontsize=20, weight="bold", color="#101827")
fig.text(.075,.883,"AXIOM Research Note 02  /  Analytical one-day loss, zero mean, 1% daily volatility; not market data.", color="#435873",fontsize=11)
fig.subplots_adjust(left=.075,right=.975,bottom=.14,top=.79,wspace=.27)
fig.savefig(root/"tails.png",dpi=160,facecolor=fig.get_facecolor())
