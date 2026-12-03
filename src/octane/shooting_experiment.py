"""Matched-budget reward comparison with held-back match and shooting assessment."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from octane.development import evaluate, schedule, write_json
from octane.shooting_suite import evaluate as evaluate_shooting
from octane.shooting_suite import schedule as shot_schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument(
        "--selection", type=Path, default=Path("results/practice-native-20261201/selection.json")
    )
    parser.add_argument("--seed", type=int, default=94101)
    parser.add_argument("--namespace", type=int, default=2026120150)
    parser.add_argument("--transitions", type=int, default=16023552)
    parser.add_argument("--rollout", type=int, default=32768)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--train-minutes", type=float, default=8)
    parser.add_argument("--arm-minutes", type=float, default=15)
    parser.add_argument("--minutes", type=float, default=35)
    parser.add_argument("--validation-matches", type=int, default=8)
    parser.add_argument("--final-matches", type=int, default=16)
    parser.add_argument("--validation-seconds", type=float, default=120)
    parser.add_argument("--final-seconds", type=float, default=180)
    parser.add_argument("--trial-pairs", type=int, default=24)
    parser.add_argument("--trial-seconds", type=float, default=8)
    args = parser.parse_args()
    if args.output.exists() or args.results.exists():
        parser.error("Use new output/result directories")
    if (
        args.transitions < args.rollout
        or args.rollout < 256
        or args.validation_matches % 2
        or args.final_matches % 2
        or min(
            args.workers,
            args.threads,
            args.trial_pairs,
            args.validation_matches,
            args.final_matches,
            args.train_minutes,
            args.arm_minutes,
            args.minutes,
            args.trial_seconds,
        )
        <= 0
    ):
        parser.error("Use positive budgets, paired match counts, and transitions >= rollout >=256")
    source = json.loads(args.selection.read_text())
    checkpoint = Path(source["checkpoint"])
    if hashlib.sha256((checkpoint / "PPO_POLICY.pt").read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError("Initialization selection checksum mismatch")
    root, results = args.output.resolve(), args.results.resolve()
    root.mkdir(parents=True)
    results.mkdir(parents=True)
    started = time.monotonic()
    deadline = started + args.minutes * 60
    validation = schedule(args.seed, args.namespace, args.validation_matches)
    final = schedule(args.seed, args.namespace + 1, args.final_matches)
    trials = shot_schedule(args.seed, args.namespace + 3, args.trial_pairs)
    plan = {
        "purpose": "one-lineage exploratory reward comparison, not independent-seed evidence",
        "source_checkpoint": str(checkpoint),
        "source_sha256": source["sha256"],
        "seed": args.seed,
        "conditions": {"control": "development_v1", "candidate": "goal_directed_v1"},
        "start_profile": "shooting_v1 for BOTH arms; curriculum effect is not isolated",
        "arm_order": ["control", "candidate"],
        "joint_transitions_per_arm": args.transitions,
        "active_minutes_cap_per_arm": args.train_minutes,
        "workflow_minutes_cap_per_arm": args.arm_minutes,
        "total_workflow_minutes_cap": args.minutes,
        "workers": args.workers,
        "threads": args.threads,
        "rollout": args.rollout,
        "validation_every_joint_transitions": args.transitions // 2,
        "frozen_refresh_joint_transitions": args.transitions // 2,
        "validation_schedule": validation,
        "validation_seconds": args.validation_seconds,
        "final_schedule": final,
        "final_seconds": args.final_seconds,
        "shooting_trials": trials,
        "trial_seconds": args.trial_seconds,
        "selection": (
            "per arm: complete validation win rate, goal difference, contacts/minute; "
            "baseline eligible; earliest tie"
        ),
        "final_access": (
            "after BOTH selections frozen; evaluate source + control + candidate on identical"
            " matches/trials"
        ),
        "primary_assessment": (
            "match win rate and goal difference; actual shooting conversion and contact proxy"
            " fractions"
        ),
        "proxy_limit": (
            "straight horizontal ray + ballistic floor bounces; ignores "
            "cars/spin/drag/walls/ceiling; not a score probability"
        ),
        "deployment": "preserve original selections; no automatic replacement or game launch",
    }
    write_json(results / "plan.json", plan)
    write_json(root / "plan.json", plan)
    selections = {}
    try:
        for name, profile in plan["conditions"].items():
            if time.monotonic() >= deadline:
                raise TimeoutError("Global study deadline before training arm")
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
                str(args.threads),
                "--rollout",
                str(args.rollout),
                "--benchmark-repeats",
                "1",
                "--reward-profile",
                profile,
                "--start-profile",
                "shooting_v1",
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
                "2",
                "--defer-final",
                "--validation-matches",
                str(args.validation_matches),
                "--validation-seconds",
                str(args.validation_seconds),
                "--final-matches",
                str(args.final_matches),
                "--final-seconds",
                str(args.final_seconds),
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
            summary = json.loads((results / name / "summary.json").read_text())
            if summary["status"] != "selection_frozen" or not summary["transition_target_met"]:
                raise RuntimeError(f"{name} did not complete the matched exposure target")
            selections[name] = json.loads((results / name / "selection.json").read_text())
            print(
                "FROZEN_ARM "
                + json.dumps(
                    {"arm": name, "selection": selections[name], "progress": summary["progress"]}
                ),
                flush=True,
            )
        write_json(results / "frozen_selections.json", selections)
        # Prevent either arm from later treating this assessment schedule as fresh.
        for name in selections:
            metadata = json.loads((root / name / "metadata.json").read_text())
            metadata["final_accessed"] = True
            metadata["final_accessed_by"] = "shooting_experiment after both selections frozen"
            write_json(root / name / "metadata.json", metadata)
            write_json(results / name / "metadata.json", metadata)
        write_json(
            results / "assessment_access.json", {"selections_frozen": True, "final_started": True}
        )
        old = json.loads((root / "control" / "metadata.json").read_text())["old_checkpoint"][
            "checkpoint"
        ]
        evaluated = {}
        for name, path in [
            ("source", checkpoint),
            *[(n, Path(v["checkpoint"])) for n, v in selections.items()],
        ]:
            result = evaluate(
                path,
                old,
                final,
                args.final_seconds,
                deadline=deadline,
                shot_metrics=True,
                destination=results / name / "replays",
                record=name == "candidate",
            )
            if not result["complete"]:
                raise TimeoutError("Incomplete final matches")
            write_json(results / f"final-{name}.json", result)
            if time.monotonic() >= deadline:
                raise TimeoutError("Deadline before shooting suite")
            shooting = evaluate_shooting(path, trials, args.trial_seconds)
            write_json(results / f"shooting-{name}.json", shooting)
            evaluated[name] = {"matches": result["summary"], "shooting": shooting["summary"]}
            print("FINAL " + json.dumps({name: evaluated[name]}), flush=True)
        summary = {
            "status": "complete",
            "workflow_seconds": time.monotonic() - started,
            "budgets_matched": True,
            "results": evaluated,
            "selected": selections,
            "interpretation": (
                "single-lineage exploratory comparison; no final-driven reselection; inspect "
                "both actual goals and proxy metrics"
            ),
        }
        write_json(results / "summary.json", summary)
        write_json(root / "summary.json", summary)
        print("COMPLETE " + json.dumps(summary), flush=True)
    except BaseException as exc:
        write_json(
            results / "failure.json",
            {
                "type": type(exc).__name__,
                "message": str(exc),
                "elapsed_seconds": time.monotonic() - started,
            },
        )
        raise


if __name__ == "__main__":
    main()
