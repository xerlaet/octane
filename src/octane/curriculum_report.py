"""Descriptive match and retention figures for paired development experiments."""

import argparse
import json
from pathlib import Path


def export(root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    summary = json.loads((root / "summary.json").read_text())
    if summary["status"] != "complete":
        raise ValueError("Figures require completed assessment")
    plan = json.loads((root / "plan.json").read_text())
    policies = ["source", *plan["arm_order"]]
    labels = ["Starting bot", *[f"{plan['arena_counts'][p]} drill arenas" for p in policies[1:]]]
    colors = ["#777777", "#0072B2", "#D55E00"]
    if plan.get("rehearsal"):
        labels[1:] = ["PPO", "PPO + rehearsal"]
    results = summary["results"]
    opponents = list(results["source"]["matches"]["by_opponent"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    x = np.arange(len(opponents))
    for index, (policy, label, color) in enumerate(zip(policies, labels, colors, strict=True)):
        axes[0].bar(
            x + (index - 1) * 0.25,
            [100 * results[policy]["matches"]["by_opponent"][o]["win_rate"] for o in opponents],
            width=0.25,
            color=color,
            label=label,
        )
    axes[0].set_xticks(x, ["Chaser", "Starting bot", "Old shaped"])
    axes[0].set_ylabel("Final match win rate (%)")
    axes[0].set_ylim(0, 110)
    axes[0].legend(fontsize=7)
    for ax, skill, key, title in [
        (axes[1], "ground", "goals", "Ground shooting goals"),
        (axes[2], "varied_air", "airborne_contacts", "Varied airborne contacts"),
    ]:
        count = results["source"][skill]["trials"]
        values = [results[p][skill][key] for p in policies]
        ax.bar(labels, values, color=colors)
        ax.set_ylim(0, count * 1.15)
        ax.set_title(f"{title} / {count}", fontsize=10)
        ax.tick_params(axis="x", labelsize=8, rotation=12)
        for i, value in enumerate(values):
            ax.text(i, value + count * 0.025, str(value), ha="center", fontsize=9)
    fig.suptitle(
        "Matched joint exposure; one paired training seed; descriptive results", fontsize=11
    )
    for extension in ("png", "pdf"):
        fig.savefig(root / f"comparison.{extension}", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), layout="constrained")
    for policy, label, color in zip(policies[1:], labels[1:], colors[1:], strict=True):
        points = []
        for path in (root / policy).glob("validation-*.json"):
            suffix = path.stem.removeprefix("validation-")
            if suffix != "baseline" and not suffix.isdigit():
                continue
            value = json.loads(path.read_text())
            if not value["complete"]:
                continue
            points.append((0 if suffix == "baseline" else int(suffix), value))
        points.sort(key=lambda row: row[0])
        exposure = [n / 1e6 for n, _ in points]
        metrics = [
            [100 * r["summary"]["by_opponent"]["current_best"]["win_rate"] for _, r in points],
            [
                100 * r["jump_validation"]["air"]["summary"]["airborne_success_rate"]
                for _, r in points
            ],
            [100 * r["jump_validation"]["ground"]["summary"]["conversion_rate"] for _, r in points],
        ]
        for ax, values in zip(axes, metrics, strict=True):
            ax.plot(exposure, values, "o-", color=color, label=label)
    for ax, title in zip(
        axes,
        ["Wins vs starting bot", "Classic airborne contacts", "Ground shooting goals"],
        strict=True,
    ):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("New joint transitions (millions)")
        ax.set_ylabel("Validation rate (%)")
        ax.set_ylim(-5, 105)
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Validation diagnostics, not independent final tests", fontsize=11)
    for extension in ("png", "pdf"):
        fig.savefig(root / f"validation_curves.{extension}", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    export(parser.parse_args().results)


if __name__ == "__main__":
    main()
