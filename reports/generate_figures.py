import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("results/reward-study/test_results.csv")))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.2), layout="constrained")
for ax, key, title, scale in zip(
    axes,
    ["win_rate", "average_goal_difference"],
    ["Win rate (%)", "Goal difference / match"],
    [100, 1],
):
    for seed, c in zip(["101", "102", "103"], ["#0072B2", "#D55E00", "#009E73"]):
        y = [
            float(
                next(r for r in rows if r["training_seed"] == seed and r["condition"] == cond)[key]
            )
            * scale
            for cond in ["simple", "shaped"]
        ]
        ax.plot([0, 1], y, "o-", color=c, label="Seed " + seed, linewidth=1.4, markersize=4)
    ax.set_xticks([0, 1], ["Simple", "Shaped"])
    ax.set_xlim(-0.2, 1.2)
    ax.set_ylabel(title)
    ax.grid(axis="y", alpha=0.2)
axes[0].legend(fontsize=7, frameon=False, loc="upper left")
axes[0].set_ylim(0, 62)
Path("reports/figures").mkdir(exist_ok=True)
fig.savefig("reports/figures/paired_seeds.pdf")
fig.savefig("reports/figures/paired_seeds.png", dpi=160)
