"""Summarize recorded practice learning and paired final outcomes without new matches."""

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
    rows = list(csv.DictReader((directory / "metrics.csv").open()))
    summary = json.loads((directory / "summary.json").read_text())
    selected = json.loads((directory / "final_evaluation.json").read_text())
    baseline = json.loads((directory / "baseline_final_evaluation.json").read_text())
    if not selected["complete"] or not baseline["complete"]:
        raise ValueError("Paired comparison requires complete evaluations")

    def key(row):
        return row["opponent"], row["seed"], row["policy_team"]

    old = {key(row): row for row in baseline["matches"]}
    if {key(row) for row in selected["matches"]} != set(old):
        raise ValueError("Final match schedules do not match")
    paired = []
    for row in selected["matches"]:
        parent = old[key(row)]
        paired.append(
            {
                "opponent": row["opponent"],
                "seed": row["seed"],
                "policy_team": row["policy_team"],
                "baseline_goal_difference": parent["goal_difference"],
                "selected_goal_difference": row["goal_difference"],
                "paired_goal_difference_change": row["goal_difference"] - parent["goal_difference"],
            }
        )
    for name, matches in [
        ("matches.csv", selected["matches"]),
        ("baseline_matches.csv", baseline["matches"]),
        ("paired_matches.csv", paired),
    ]:
        with (directory / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(matches[0]))
            writer.writeheader()
            writer.writerows(matches)
    comparison = {
        "practice_only": True,
        "development_lineages": 1,
        "matches_per_policy": len(paired),
        "selected_checkpoint": summary["selected_checkpoint"],
        "baseline": baseline["summary"],
        "selected": selected["summary"],
        "win_rate_change": selected["summary"]["win_rate"] - baseline["summary"]["win_rate"],
        "mean_paired_goal_difference_change": float(
            np.mean([p["paired_goal_difference_change"] for p in paired])
        ),
        "training": {
            "joint_transitions": int(rows[-1]["transitions"]),
            "learner_transitions": int(rows[-1]["learner_transitions"]),
            "active_seconds": float(rows[-1]["training_seconds"]),
            "optimizer_steps": int(rows[-1]["total_optimizer_steps"]),
            "median_joint_sps": float(np.median([float(r["overall_sps"]) for r in rows])),
            "median_learner_sps": float(np.median([float(r["learner_sps"]) for r in rows])),
        },
        "limitations": [
            "Single development lineage, limited opponents and paired kickoff seeds",
            "Final outcomes do not reselect checkpoint; no significance/general-skill claim",
            "Throughput excludes validation/checkpointing; active time and workflow time both recorded",
        ],
    }
    (directory / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    validation = []
    for path in directory.glob("validation-*.json"):
        value = json.loads(path.read_text())
        if not value.get("complete"):
            continue
        label = path.stem.removeprefix("validation-")
        if label.isdigit():
            elapsed = (
                float(
                    min(rows, key=lambda r: abs(int(r["transitions"]) - int(label)))[
                        "training_seconds"
                    ]
                )
                / 60
            )
        else:
            elapsed = 0
        validation.append((elapsed, value))
    validation.sort(key=lambda pair: pair[0])
    with (directory / "validation_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "active_minutes",
                "checkpoint",
                "opponent",
                "matches",
                "win_rate",
                "average_goal_difference",
            ],
        )
        writer.writeheader()
        for t, value in validation:
            for opponent, metrics in value["summary"]["by_opponent"].items():
                writer.writerow(
                    {
                        "active_minutes": t,
                        "checkpoint": value["checkpoint"],
                        "opponent": opponent,
                        **{
                            k: metrics[k]
                            for k in ("matches", "win_rate", "average_goal_difference")
                        },
                    }
                )
    minutes = np.array([float(r["training_seconds"]) / 60 for r in rows])
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), constrained_layout=True)
    width = min(25, len(rows))

    def smooth(values):
        return np.convolve(values, np.ones(width), mode="same") / np.convolve(
            np.ones(len(values)), np.ones(width), mode="same"
        )

    for col, label in [
        ("contacts_per_minute", "Contact intervals / learner minute"),
        ("goals_per_minute", "Goals / learner minute"),
    ]:
        axes[0].plot(minutes, smooth(np.array([float(r[col]) for r in rows])), label=label)
    axes[0].set_ylabel("Training behavior (smoothed)")
    for col, label in [
        ("overall_sps", "Joint transitions/s"),
        ("learner_sps", "Learner transitions/s"),
    ]:
        axes[1].plot(minutes, smooth(np.array([float(r[col]) for r in rows])), label=label)
    axes[1].set_ylabel("Collection + critic + PPO")
    for opponent in ("ball_chaser_v1", "old_shaped_101"):
        points = [
            (t, v["summary"]["by_opponent"][opponent]["average_goal_difference"])
            for t, v in validation
        ]
        axes[2].plot(*zip(*points, strict=True), marker="o", label=opponent)
    axes[2].axhline(0, color="gray", linewidth=0.8)
    axes[2].set_ylabel("Validation goal difference / match")
    axes[2].set_xlabel("Active training minutes (excludes evaluation/checkpointing)")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle("Octane practice continuation — one development lineage")
    for ext in ("png", "svg"):
        fig.savefig(directory / f"training_progress.{ext}", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    names = ["Chaser", "Old shaped policy"]
    x = np.arange(2)
    for i, (label, value) in enumerate(
        [("Initialization baseline", baseline), ("Validation-selected policy", selected)]
    ):
        metrics = [
            value["summary"]["by_opponent"][name] for name in ("ball_chaser_v1", "old_shaped_101")
        ]
        axes[0].bar(
            x + (i - 0.5) * 0.35, [m["win_rate"] * 100 for m in metrics], width=0.35, label=label
        )
        axes[1].bar(
            x + (i - 0.5) * 0.35,
            [m["average_goal_difference"] for m in metrics],
            width=0.35,
            label=label,
        )
    axes[0].set_ylabel("Final win rate (%)")
    axes[0].set_ylim(0, 100)
    axes[1].set_ylabel("Final goal difference / match")
    axes[1].axhline(0, color="gray", linewidth=0.8)
    for ax in axes:
        ax.set_xticks(x, names)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle(
        f"Paired practice assessment — {len(paired) // 2} matches/opponent; single lineage"
    )
    for ext in ("png", "svg"):
        fig.savefig(directory / f"final_comparison.{ext}", dpi=150)
    plt.close(fig)
    print(json.dumps(comparison, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    report(parser.parse_args().directory)


if __name__ == "__main__":
    main()
