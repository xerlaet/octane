"""Freeze validation-selected checkpoints before evaluating the untouched test split."""

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

from octane.analysis import plot_test_summary
from octane.evaluate import schedule
from octane.experiment import run_command


def select_checkpoints(manifest):
    selected = []
    for job in manifest["jobs"]:
        candidates = [e for e in job["evaluations"] if int(Path(e["checkpoint"]).name) > 0]
        if not candidates:
            raise ValueError("Every training job needs validation evaluations")
        best = max(
            candidates,
            key=lambda evaluation: (
                evaluation["win_rate"],
                evaluation["average_goal_difference"],
                -int(Path(evaluation["checkpoint"]).name),
            ),
        )
        selected.append(
            {
                "condition": job["condition"],
                "training_seed": job["seed"],
                "checkpoint": best["checkpoint"],
                "validation_win_rate": best["win_rate"],
                "validation_goal_difference": best["average_goal_difference"],
            }
        )
    pairs = {(row["condition"], row["training_seed"]) for row in selected}
    seeds = {row["training_seed"] for row in selected}
    expected = {(condition, seed) for condition in ("simple", "shaped") for seed in seeds}
    if len(selected) != len(pairs) or pairs != expected or len(seeds) < 3:
        raise ValueError(
            "Final evaluation requires both conditions and at least three unique seeds"
        )
    return selected


def summarize_seeds(rows):
    summary = {}
    for condition in ("simple", "shaped"):
        values = [row for row in rows if row["condition"] == condition]
        summary[condition] = {"training_seeds": len(values)}
        for metric in ("win_rate", "average_goal_difference"):
            data = [v[metric] for v in values]
            summary[condition][metric + "_mean"] = statistics.mean(data)
            summary[condition][metric + "_std"] = statistics.stdev(data)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matches", type=int, default=100)
    parser.add_argument("--test-seed", type=int, default=42)
    args = parser.parse_args()
    if args.matches < 2 or args.matches % 2 or args.test_seed < 0:
        parser.error("Use an even positive match count and nonnegative test seed")
    manifest = json.loads((args.experiment / "manifest.json").read_text())
    plan = json.loads((args.experiment / "plan.json").read_text())
    selected = select_checkpoints(manifest)
    args.output.mkdir(parents=True, exist_ok=False)
    for row in selected:
        row["sha256"] = hashlib.sha256(
            (Path(row["checkpoint"]) / "PPO_POLICY.pt").read_bytes()
        ).hexdigest()
    freeze = {
        "selection_rule": (
            "trained checkpoints only: max validation win rate; then goal difference; then earliest"
        ),
        "selected": selected,
        "matches_per_seed": args.matches,
        "seconds": plan["seconds"],
        "test_root_seed": args.test_seed,
        "test_schedule": schedule(args.matches, args.test_seed, "test"),
        "training_plan": plan,
        "note": "Written before any test match; no test-driven checkpoint reselection.",
    }
    (args.output / "frozen_selection.json").write_text(json.dumps(freeze, indent=2) + "\n")
    results = []
    with (args.output / "test_results.csv").open("w", newline="") as stream:
        writer = None
        for row in selected:
            name = f"{row['condition']}-seed-{row['training_seed']}"
            print(f"Final test: {name}", flush=True)
            evaluation = args.output / "evaluations" / name
            run_command(
                [
                    "octane.evaluate",
                    "--checkpoint",
                    row["checkpoint"],
                    "--matches",
                    str(args.matches),
                    "--seconds",
                    str(plan["seconds"]),
                    "--split",
                    "test",
                    "--seed",
                    str(args.test_seed),
                    "--output",
                    str(evaluation),
                ],
                args.output / (name + ".log"),
            )
            result = {
                "condition": row["condition"],
                "training_seed": row["training_seed"],
                "checkpoint": row["checkpoint"],
                **json.loads((evaluation / "summary.json").read_text()),
            }
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(result))
                writer.writeheader()
            writer.writerow(result)
            stream.flush()
            results.append(result)
            print(
                f"  {result['wins']} wins, {result['draws']} draws; "
                f"mean goal difference {result['average_goal_difference']:.2f}",
                flush=True,
            )
    summary = summarize_seeds(results)
    (args.output / "test_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_test_summary(summary, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
