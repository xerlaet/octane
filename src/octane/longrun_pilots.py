"""Bounded league/ground and low-interception pilots before overnight configuration."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from octane.development import evaluate, write_json
from octane.interceptions import evaluate as evaluate_air
from octane.interceptions import schedule as air_schedule
from octane.shooting_suite import evaluate as evaluate_ground
from octane.shooting_suite import schedule as ground_schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument(
        "--selection", type=Path, default=Path("results/shooting-20261201/control/selection.json")
    )
    parser.add_argument("--seed", type=int, default=95101)
    parser.add_argument("--namespace", type=int, default=2026120400)
    parser.add_argument("--transitions", type=int, default=24018944)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--rollout", type=int, default=32768)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--train-minutes", type=float, default=15)
    parser.add_argument("--arm-minutes", type=float, default=22)
    parser.add_argument("--minutes", type=float, default=52)
    parser.add_argument("--validation-matches", type=int, default=8)
    parser.add_argument("--final-matches", type=int, default=12)
    parser.add_argument("--match-seconds", type=float, default=180)
    parser.add_argument("--trial-pairs", type=int, default=24)
    parser.add_argument("--air-pairs", type=int, default=16)
    args = parser.parse_args()
    if args.output.exists() or args.results.exists():
        parser.error("Use new paths")
    root, results = args.output.resolve(), args.results.resolve()
    root.mkdir(parents=True)
    results.mkdir(parents=True)
    source = json.loads(args.selection.read_text())
    checkpoint = Path(source["checkpoint"])
    assert (
        hashlib.sha256((checkpoint / "PPO_POLICY.pt").read_bytes()).hexdigest() == source["sha256"]
    )
    from octane.development import schedule

    validation = schedule(args.seed, args.namespace, args.validation_matches)
    final = schedule(args.seed, args.namespace + 1, args.final_matches)
    for target, ns, count in [
        (validation, args.namespace + 2, args.validation_matches),
        (final, args.namespace + 3, args.final_matches),
    ]:
        target.extend(
            {**r, "opponent": "current_best"}
            for r in schedule(args.seed, ns, count)
            if r["opponent"] == "old_shaped_101"
        )
    ground_trials = ground_schedule(args.seed, args.namespace + 4, args.trial_pairs)
    air_trials = air_schedule(args.seed, args.namespace + 6, args.air_pairs)
    plan = {
        "source": source,
        "seed": args.seed,
        "namespace": args.namespace,
        "arms": {"ground": "shooting_v1", "interception": "low_intercept_v1"},
        "joint_transitions_each": args.transitions,
        "active_minutes_cap_each": args.train_minutes,
        "workflow_minutes_cap_each": args.arm_minutes,
        "total_minutes_cap": args.minutes,
        "workers": args.workers,
        "rollout": args.rollout,
        "reward": "development_v1 unchanged",
        "opponents": "40% current self-play, 15% script, 45% uniform frozen league on normal arenas",
        "league_anchors": [
            "results/shooting-20261201/control/selection.json",
            "results/practice-native-20261201/selection.json",
            "results/playable-20261201/selection.json",
        ],
        "rolling_snapshots": 3,
        "interception_arenas": (
            "round(0.1*workers), each 12-decision/0.8s task; attacker is learner, distant "
            "script opponent"
        ),
        "hard_drill_deadline": (
            "true task terminal, zero bootstrap and zero terminal potential; no airtime "
            "reward added"
        ),
        "validation": validation,
        "validation_seconds": 120,
        "final": final,
        "final_seconds": args.match_seconds,
        "ground_trials": ground_trials,
        "air_trials": air_trials,
        "selection": (
            "complete match validation win rate, goal difference, contacts; baseline "
            "eligible; earliest tie"
        ),
        "assessment": (
            "all policy choices frozen before source/ground/interception assessments; no "
            "checkpoint reselection from final"
        ),
        "interception_promotion_gate": {
            "airborne_success_min": 0.25,
            "extra_airborne_successes_vs_source": 4,
            "ground_goals_drop_vs_ground_max": 2,
            "win_rate_drop_vs_ground_max": 0.10,
            "goal_difference_drop_vs_ground_max": 0.5,
        },
        "limits": (
            "one lineage, variable simulator outcomes, current_best also a training anchor; "
            "no independent-opponent or significance claim"
        ),
        "overnight": "prepare 8-hour workflow only; no overnight process launched by this pilot",
    }
    write_json(results / "plan.json", plan)
    write_json(root / "plan.json", plan)
    started = time.monotonic()
    deadline = started + args.minutes * 60
    selections = {}
    try:
        for name, profile in plan["arms"].items():
            command = [
                sys.executable,
                "-m",
                "octane.practice",
                "--initialize",
                str(checkpoint),
                "--output",
                str(root / name),
                "--results",
                str(results / name),
                "--seed",
                str(args.seed),
                "--namespace",
                str(args.namespace),
                "--device",
                args.device,
                "--workers",
                str(args.workers),
                "--sim-threads",
                "8",
                "--rollout",
                str(args.rollout),
                "--benchmark-repeats",
                "1",
                "--league",
                "--strong-validation",
                "--start-profile",
                profile,
                "--max-transitions",
                str(args.transitions),
                "--evaluate-every-transitions",
                str(args.transitions // 2),
                "--snapshot-every-transitions",
                str(args.transitions // 2),
                "--train-minutes",
                str(args.train_minutes),
                "--minutes",
                str(args.arm_minutes),
                "--reserve-minutes",
                str(min(3, args.arm_minutes / 3)),
                "--validation-seconds",
                str(min(120, args.match_seconds)),
                "--defer-final",
                "--validation-matches",
                str(args.validation_matches),
                "--final-matches",
                str(args.final_matches),
                "--final-seconds",
                str(args.match_seconds),
            ]
            print("START_ARM " + name, flush=True)
            with (root / f"{name}.log").open("w") as log:
                subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=max(1, deadline - time.monotonic()),
                    env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                )
            result = json.loads((results / name / "summary.json").read_text())
            if result["status"] != "selection_frozen" or not result["transition_target_met"]:
                raise RuntimeError("Pilot did not reach matched exposure")
            selections[name] = json.loads((results / name / "selection.json").read_text())
            print("FROZEN " + name + " " + str(selections[name]["validation_score"]), flush=True)
        write_json(results / "frozen_selections.json", selections)
        old = json.loads((root / "ground/metadata.json").read_text())["old_checkpoint"][
            "checkpoint"
        ]
        for name in selections:
            m = json.loads((root / name / "metadata.json").read_text())
            m["final_accessed"] = True
            m["final_accessed_by"] = "longrun_pilots"
            write_json(root / name / "metadata.json", m)
            write_json(results / name / "metadata.json", m)
        assessed = {}
        for name, path in [
            ("source", checkpoint),
            *[(n, Path(s["checkpoint"])) for n, s in selections.items()],
        ]:
            match = evaluate(
                path,
                old,
                final,
                args.match_seconds,
                deadline=deadline,
                shot_metrics=True,
                opponent_checkpoints={"current_best": str(checkpoint)},
                destination=results / name / "replays",
                record=name == "interception",
            )
            if not match["complete"]:
                raise TimeoutError("Incomplete pilot assessment")
            write_json(results / f"final-{name}.json", match)
            if time.monotonic() > deadline:
                raise TimeoutError("Pilot deadline")
            ground = evaluate_ground(path, ground_trials)
            air = evaluate_air(path, air_trials)
            write_json(results / f"ground-{name}.json", ground)
            write_json(results / f"air-{name}.json", air)
            assessed[name] = {
                "matches": match["summary"],
                "ground": ground["summary"],
                "air": air["summary"],
            }
            print("ASSESS " + json.dumps({name: assessed[name]}), flush=True)
        gate = plan["interception_promotion_gate"]
        a = assessed["interception"]
        g = assessed["ground"]
        s = assessed["source"]
        checks = {
            "airborne_rate": a["air"]["airborne_success_rate"] >= gate["airborne_success_min"],
            "airborne_improvement": a["air"]["airborne_contacts"] - s["air"]["airborne_contacts"]
            >= gate["extra_airborne_successes_vs_source"],
            "ground_conversion": a["ground"]["goals"]
            >= g["ground"]["goals"] - gate["ground_goals_drop_vs_ground_max"],
            "match_wins": a["matches"]["win_rate"]
            >= g["matches"]["win_rate"] - gate["win_rate_drop_vs_ground_max"],
            "match_goal_difference": a["matches"]["average_goal_difference"]
            >= g["matches"]["average_goal_difference"] - gate["goal_difference_drop_vs_ground_max"],
        }
        summary = {
            "status": "complete",
            "workflow_seconds": time.monotonic() - started,
            "results": assessed,
            "selections": selections,
            "interception_gate": checks,
            "interception_promoted": all(checks.values()),
            "recommended_profile": "low_intercept_v1" if all(checks.values()) else "shooting_v1",
            "recommendation_uses_exploratory_final": True,
            "overnight_started": False,
        }
        write_json(results / "summary.json", summary)
        write_json(root / "summary.json", summary)
        print("COMPLETE " + json.dumps(summary), flush=True)
    except BaseException as exc:
        write_json(
            results / "failure.json",
            {"error": repr(exc), "elapsed_seconds": time.monotonic() - started},
        )
        raise


if __name__ == "__main__":
    main()
