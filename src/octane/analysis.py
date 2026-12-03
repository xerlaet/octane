"""Plot held-out performance and training diagnostics; never compare reward totals."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def aggregate(rows):
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        key = (row["condition"], int(row["training_seed"]), int(row["timesteps"]))
        if key in seen:
            raise ValueError(f"Duplicate condition/seed/checkpoint: {key}")
        seen.add(key)
        groups[(key[0], key[2])].append(row)
    result = []
    for (condition, timesteps), values in sorted(groups.items()):
        entry = {"condition": condition, "timesteps": timesteps, "training_seeds": len(values)}
        for metric in ("win_rate", "average_goal_difference"):
            data = [float(v[metric]) for v in values]
            entry[metric + "_mean"] = float(np.mean(data))
            entry[metric + "_std"] = float(np.std(data, ddof=1)) if len(data) > 1 else None
        result.append(entry)
    return result


def write_plots(directory):
    directory = Path(directory)
    with (directory / "learning_curve.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("No completed validation evaluations to plot")
    aggregated = aggregate(rows)
    (directory / "aggregate.json").write_text(json.dumps(aggregated, indent=2) + "\n")
    colors = {"simple": "#3474a8", "shaped": "#c76a24"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for condition in sorted({r["condition"] for r in rows}):
        selected = [r for r in aggregated if r["condition"] == condition]
        x = [r["timesteps"] for r in selected]
        for ax, metric, title in zip(
            axes,
            ("win_rate", "average_goal_difference"),
            ("Win rate", "Mean goal difference"),
            strict=True,
        ):
            y = np.array([r[metric + "_mean"] for r in selected])
            spread = np.array([r[metric + "_std"] or 0 for r in selected])
            ax.plot(x, y, "o-", label=condition, color=colors.get(condition))
            if any(r["training_seeds"] > 1 for r in selected):
                lower, upper = y - spread, y + spread
                if metric == "win_rate":
                    lower, upper = np.maximum(lower, 0), np.minimum(upper, 1)
                ax.fill_between(x, lower, upper, alpha=0.18, color=colors.get(condition))
            ax.set(xlabel="Training agent timesteps", ylabel=title)
            ax.grid(alpha=0.2)
            ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    axes[0].set_ylim(-0.03, 1.03)
    axes[1].axhline(0, color="gray", linewidth=0.8)
    axes[0].legend()
    seed_count = max(r["training_seeds"] for r in aggregated)
    fig.suptitle(
        "Validation vs frozen ball chaser · "
        + (
            "single training seed; exploratory"
            if seed_count == 1
            else "mean ± 1 SD across training seeds"
        )
    )
    fig.savefig(directory / "validation_learning_curve.png", dpi=180)
    fig.savefig(directory / "validation_learning_curve.svg")
    plt.close(fig)

    manifest = json.loads((directory / "manifest.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for job in manifest["jobs"]:
        metrics = Path(job["run"]) / "metrics.csv"
        with metrics.open() as stream:
            training = list(csv.DictReader(stream))
        x = [int(r["Cumulative Timesteps"]) for r in training]
        for ax, metric in zip(axes, ("Policy Entropy", "Overall Steps per Second"), strict=True):
            ax.plot(
                x,
                [float(r[metric]) for r in training],
                alpha=0.7,
                color=colors.get(job["condition"]),
                label=f"{job['condition']} {job['seed']}",
            )
            ax.set(xlabel="Training agent timesteps", ylabel=metric)
            ax.grid(alpha=0.2)
            ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    axes[0].legend(fontsize=8)
    fig.savefig(directory / "training_diagnostics.png", dpi=180)
    plt.close(fig)
    return aggregated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    write_plots(args.directory)
    print(f"Plots saved to {args.directory}")


def plot_test_summary(summary, output):
    """Independent-seed sample SD, with the win-rate axis bounded to [0,1]."""
    output = Path(output)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained")
    conditions = ("simple", "shaped")
    for ax, metric, label in zip(
        axes,
        ("win_rate", "average_goal_difference"),
        ("Test win rate", "Test mean goal difference"),
        strict=True,
    ):
        means = np.array([summary[c][metric + "_mean"] for c in conditions])
        stds = np.array([summary[c][metric + "_std"] for c in conditions])
        lower, upper = stds.copy(), stds.copy()
        if metric == "win_rate":
            lower, upper = np.minimum(lower, means), np.minimum(upper, 1 - means)
            ax.set_ylim(0, 1.05)
        ax.bar(
            conditions,
            means,
            yerr=np.array([lower, upper]),
            capsize=5,
            color=("#3474a8", "#c76a24"),
        )
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("Held-out test · mean ± 1 SD across three training seeds")
    fig.savefig(output / "test_comparison.png", dpi=180)
    fig.savefig(output / "test_comparison.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
