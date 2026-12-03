"""Plot a recorded shooting reward comparison without evaluating more matches."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def report(directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    if summary["status"] != "complete":
        raise ValueError("Comparison is incomplete")
    names = ["source", "control", "candidate"]
    labels = ["Starting policy", "Current rewards", "Goal-directed rewards"]
    values = summary["results"]
    rows = []
    for name in names:
        matches = json.loads((directory / f"final-{name}.json").read_text())["matches"]
        trials = json.loads((directory / f"shooting-{name}.json").read_text())["trials"]
        for filename, data in [(f"matches-{name}.csv", matches), (f"trials-{name}.csv", trials)]:
            with (directory / filename).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
        rows.append(
            {
                "policy": name,
                "win_rate": values[name]["matches"]["win_rate"],
                "goal_difference": values[name]["matches"]["average_goal_difference"],
                "shooting_goals": values[name]["shooting"]["goals"],
                "shooting_trials": values[name]["shooting"]["trials"],
                "shooting_conversion": values[name]["shooting"]["conversion_rate"],
                "match_on_target_touch_fraction": values[name]["matches"][
                    "on_target_touch_fraction"
                ],
                "drill_on_target_touch_fraction": values[name]["shooting"][
                    "on_target_touch_fraction"
                ],
            }
        )
    with (directory / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    charts = [
        ("shooting_conversion", "Real shooting conversion (%)", 100),
        ("goal_difference", "Match goal difference / match", 1),
        ("win_rate", "Match win rate (%)", 100),
        ("match_on_target_touch_fraction", "Match on-target touches: proxy (%)", 100),
    ]
    for ax, (key, label, scale) in zip(axes.flat, charts, strict=True):
        heights = [row[key] * scale for row in rows]
        bars = ax.bar(labels, heights, color=["#777777", "#2677b8", "#e28724"])
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.2)
        ax.tick_params(axis="x", labelrotation=12)
        if scale == 100:
            ax.set_ylim(0, 100)
        for b, h in zip(bars, heights, strict=True):
            ax.annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h), ha="center", va="bottom")
    fig.suptitle("Goal-directed reward practice — one lineage; common shooting curriculum")
    for ext in ("png", "svg"):
        fig.savefig(directory / f"comparison.{ext}", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    for name, label in zip(names[1:], labels[1:], strict=True):
        metrics = list(csv.DictReader((directory / name / "metrics.csv").open()))
        steps = np.array([int(row["transitions"]) / 1e6 for row in metrics])
        target = np.array([float(row["on_target_touch_fraction"]) for row in metrics])
        width = min(20, len(target))
        kernel = np.ones(width)
        target = np.convolve(target, kernel, mode="same") / np.convolve(
            np.ones(len(target)), kernel, mode="same"
        )
        axes[0].plot(steps, target, label=label)
        validations = []
        for path in (directory / name).glob("validation-*.json"):
            value = json.loads(path.read_text())
            suffix = path.stem.removeprefix("validation-")
            if value.get("complete"):
                validations.append(
                    (
                        int(suffix) / 1e6 if suffix.isdigit() else 0,
                        value["summary"]["average_goal_difference"],
                    )
                )
        validations.sort()
        axes[1].plot(*zip(*validations, strict=True), marker="o", label=label)
    axes[0].set_ylabel("On-target contact fraction (smoothed proxy)")
    axes[1].set_ylabel("Validation goal difference / match")
    axes[1].set_xlabel("New joint transitions (millions)")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)
    fig.suptitle("Matched training exposure — reward totals are not compared")
    for ext in ("png", "svg"):
        fig.savefig(directory / f"learning.{ext}", dpi=150)
    plt.close(fig)
    print(json.dumps(rows, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    report(parser.parse_args().directory)


if __name__ == "__main__":
    main()
