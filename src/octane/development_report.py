"""Plot a completed development run without training or accessing new matches."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def plot(directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(directory)
    rows = list(csv.DictReader((directory / "metrics.csv").open()))
    if not rows:
        raise ValueError("No training metrics to plot")
    minutes = np.array([float(r["elapsed_seconds"]) / 60 for r in rows])
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), constrained_layout=True)
    width = min(15, len(rows))

    def smooth(values):
        kernel = np.ones(width)
        return np.convolve(values, kernel, mode="same") / np.convolve(
            np.ones(len(values)), kernel, mode="same"
        )

    for column, label in (
        ("contacts_per_minute", "Contact intervals / learner min"),
        ("goals_per_minute", "Goals / learner min"),
    ):
        values = np.array([float(r[column]) for r in rows])
        axes[0].plot(minutes, smooth(values), label=label)
    axes[0].set_ylabel("Training behavior (smoothed)")
    axes[0].legend(loc="upper right")
    axes[1].plot(minutes, [float(r["entropy"]) for r in rows], label="Categorical entropy")
    axes[1].plot(minutes, [float(r["post_update_kl"]) for r in rows], label="Post-update KL")
    axes[1].set_ylabel("Policy diagnostics")
    axes[1].legend(loc="upper right")
    validations = []
    for path in directory.glob("validation-*.json"):
        value = json.loads(path.read_text())
        if path.stem == "validation-warm-start":
            elapsed = minutes[0]
        else:
            steps = int(path.stem.removeprefix("validation-"))
            elapsed = (
                float(
                    min(rows, key=lambda r: abs(int(r["transitions"]) - steps))["elapsed_seconds"]
                )
                / 60
            )
        validations.append((elapsed, value))
    validations.sort(key=lambda pair: pair[0])
    for opponent in ("ball_chaser_v1", "old_shaped_101"):
        points = [
            (t, v["summary"]["by_opponent"][opponent]["win_rate"])
            for t, v in validations
            if opponent in v["summary"]["by_opponent"]
        ]
        if points:
            axes[2].plot(*zip(*points, strict=True), marker="o", label=opponent)
    axes[2].set_ylabel("Validation win rate")
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].set_xlabel("Elapsed workflow minutes")
    axes[2].legend(loc="upper right")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle("Octane development: one training seed; validation is used for selection")
    for extension in ("png", "svg"):
        fig.savefig(directory / f"training_progress.{extension}", dpi=160)
    plt.close(fig)
    # Flat exports make per-match scores and checkpoint selection easy to review.
    final_path = directory / "final_evaluation.json"
    if final_path.exists():
        matches = json.loads(final_path.read_text())["matches"]
        if matches:
            with (directory / "matches.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(matches[0]))
                writer.writeheader()
                writer.writerows(matches)
    with (directory / "validation_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "elapsed_minutes",
                "checkpoint",
                "opponent",
                "matches",
                "win_rate",
                "average_goal_difference",
            ],
        )
        writer.writeheader()
        for elapsed, value in validations:
            for opponent, summary in value["summary"]["by_opponent"].items():
                writer.writerow(
                    {
                        "elapsed_minutes": elapsed,
                        "checkpoint": value["checkpoint"],
                        "opponent": opponent,
                        **{
                            key: summary[key]
                            for key in ("matches", "win_rate", "average_goal_difference")
                        },
                    }
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    plot(args.directory)


if __name__ == "__main__":
    main()
