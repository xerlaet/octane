"""Recompute the report's two reward-study tables from saved final match summaries."""

import argparse
import csv
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scores", nargs="?", type=Path, default=Path("results/reward-study/test_results.csv")
    )
    args = parser.parse_args()
    with args.scores.open(newline="") as stream:
        rows = list(csv.DictReader(stream))

    print("Table 1: mean ± sample SD across training seeds")
    print("| Reward | Win rate (%) | Goal difference / match |")
    print("| --- | ---: | ---: |")
    for condition in ("simple", "shaped"):
        selected = [row for row in rows if row["condition"] == condition]
        wins = [100 * float(row["win_rate"]) for row in selected]
        goals = [float(row["average_goal_difference"]) for row in selected]
        print(
            f"| {condition.title()} | {statistics.mean(wins):.2f} ± "
            f"{statistics.stdev(wins):.2f} | {statistics.mean(goals):.3f} ± "
            f"{statistics.stdev(goals):.3f} |"
        )

    print("\nTable 2: paired seed-level results")
    print("| Seed | Simple W/L/D | Shaped W/L/D | Simple GD | Shaped GD |")
    print("| --- | --- | --- | ---: | ---: |")
    for seed in sorted({int(row["training_seed"]) for row in rows}):
        pair = {row["condition"]: row for row in rows if int(row["training_seed"]) == seed}
        scores = [
            "/".join(pair[c][key] for key in ("wins", "losses", "draws"))
            for c in ("simple", "shaped")
        ]
        goals = [float(pair[c]["average_goal_difference"]) for c in ("simple", "shaped")]
        print(f"| {seed} | {scores[0]} | {scores[1]} | {goals[0]:+.2f} | {goals[1]:+.2f} |")


if __name__ == "__main__":
    main()
