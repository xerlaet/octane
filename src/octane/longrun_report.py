"""Export actual pilot match/trial outcomes and descriptive comparison figures."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from octane.development import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    root = args.results
    summary = json.loads((root / "summary.json").read_text())
    plan = json.loads((root / "plan.json").read_text())
    policies = ["source", "ground", "interception"]
    datasets = {}
    for category, field in [("final", "matches"), ("ground", "trials"), ("air", "trials")]:
        records = []
        for policy in policies:
            value = json.loads((root / f"{category}-{policy}.json").read_text())
            assert value["complete"]
            datasets[category, policy] = value
            records.extend({"policy": policy, **row} for row in value[field])
        with (root / f"{category}_outcomes.csv").open("w") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    verified = {}
    source = plan["source"]
    for label, selection in [("source", source), *summary["selections"].items()]:
        digest = hashlib.sha256(
            (Path(selection["checkpoint"]) / "PPO_POLICY.pt").read_bytes()
        ).hexdigest()
        assert digest == selection["sha256"]
        verified[label] = digest
    source_matches = datasets["final", "source"]["matches"]
    for policy in policies:
        matches = datasets["final", policy]["matches"]
        assert len(matches) == len(plan["final"])
        for actual, expected in zip(matches, plan["final"], strict=True):
            assert all(
                actual[k] == expected[k] for k in ("opponent", "match", "seed", "policy_team")
            )
        for category in ["ground", "air"]:
            actual = datasets[category, policy]["trials"]
            expected = plan[f"{category}_trials"]
            assert len(actual) == len(expected)
            assert all(all(a[k] == e[k] for k in e) for a, e in zip(actual, expected, strict=True))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), layout="constrained")
    colors = ["#777777", "#0072B2", "#D55E00"]
    opponents = list(datasets["final", "source"]["summary"]["by_opponent"])
    x = np.arange(len(opponents))
    for i, policy in enumerate(policies):
        values = datasets["final", policy]["summary"]["by_opponent"]
        axes[0].bar(
            x + (i - 1) * 0.24,
            [100 * values[o]["win_rate"] for o in opponents],
            width=0.24,
            color=colors[i],
            label=policy,
        )
    axes[0].set_xticks(
        x,
        ["Chaser", "Source", "Old shaped"]
        if opponents == ["ball_chaser_v1", "current_best", "old_shaped_101"]
        else opponents,
        rotation=15,
    )
    axes[0].set_ylabel("Match win rate (%)")
    axes[0].legend(fontsize=8)
    for ax, category, key, title in [
        (axes[1], "ground", "goals", "Actual shooting goals"),
        (axes[2], "air", "airborne_contacts", "Airborne-contact successes"),
    ]:
        values = [datasets[category, p]["summary"][key] for p in policies]
        count = len(datasets[category, "source"]["trials"])
        ax.bar(policies, values, color=colors)
        ax.set_ylim(0, count * 1.12)
        ax.set_title(f"{title} / {count}", fontsize=10)
        for i, value in enumerate(values):
            ax.text(i, value + count * 0.02, str(value), ha="center", fontsize=9)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle(
        "Exploratory pilots: one lineage, shared assessment schedules; no uncertainty estimate",
        fontsize=11,
    )
    for extension in ("png", "svg"):
        fig.savefig(root / f"comparison.{extension}", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), layout="constrained")
    for policy, color in zip(policies[1:], colors[1:], strict=True):
        with (root / policy / "metrics.csv").open() as file:
            rows = list(csv.DictReader(file))
        for ax, key, title in zip(
            axes,
            ["overall_sps", "airborne_contacts_per_minute", "post_update_kl"],
            ["Full-loop joint transitions/s", "Training airborne contacts/min", "Post-update KL"],
            strict=True,
        ):
            xv = np.array([float(r["transitions"]) / 1e6 for r in rows])
            yv = np.array([float(r[key]) for r in rows])
            window = min(25, len(rows))
            ax.plot(
                xv[window - 1 :],
                np.convolve(yv, np.ones(window) / window, mode="valid"),
                color=color,
                label=policy,
            )
            ax.set_xlabel("Additional joint transitions (millions)")
            ax.set_title(title, fontsize=10)
    axes[0].legend(fontsize=8)
    fig.suptitle(
        "Moving averages over up to 25 updates; training diagnostics are not playing strength",
        fontsize=11,
    )
    for extension in ("png", "svg"):
        fig.savefig(root / f"learning.{extension}", dpi=150)
    plt.close(fig)
    write_json(
        root / "verification.json",
        {
            "status": "passed",
            "policy_sha256": verified,
            "selected_is_source": {p: verified[p] == verified["source"] for p in policies[1:]},
            "identical_policy_note": (
                "Simulator trajectories can differ even for identical selected policy "
                "weights; do not treat a copied baseline as a learned improvement"
            ),
            "matched_final_matches_each": len(source_matches),
            "complete_ground_and_air_schedules": True,
            "frozen_before_final": all(
                s["frozen_before_final"] for s in summary["selections"].values()
            ),
            "note": (
                "Descriptive one-lineage pilots; exploratory profile selection consumes assessments"
            ),
        },
    )


if __name__ == "__main__":
    main()
