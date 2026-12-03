"""Run paired training jobs, evaluate retained checkpoints, and plot validation curves."""

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path

from octane.analysis import write_plots
from octane.evaluate import schedule


def checkpoint_schedule(checkpoints, fractions, target):
    """Nearest saved checkpoint at or above each requested fraction of the budget."""
    checkpoints = sorted(checkpoints, key=lambda p: int(p.name))
    selected = []
    for threshold in (0, *(math.ceil(f * target) for f in fractions)):
        eligible = [p for p in checkpoints if int(p.name) >= threshold]
        if not eligible:
            raise ValueError(f"Missing checkpoint at/after timestep {threshold}")
        if eligible[0] not in selected:
            selected.append(eligible[0])
    return selected


def run_command(args, log):
    with log.open("w") as stream:
        subprocess.run(
            [sys.executable, "-u", "-m", *args], stdout=stream, stderr=subprocess.STDOUT, check=True
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Fresh experiment directory")
    parser.add_argument("--timesteps", type=int, default=1000000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--matches", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--validation-seed", type=int, default=42)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.5, 1.0])
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    args = parser.parse_args()
    if (
        args.timesteps < 10000
        or args.matches < 2
        or args.matches % 2
        or args.seconds <= 0
        or not math.isfinite(args.seconds)
        or len(set(args.seeds)) != len(args.seeds)
        or any(s < 0 or s >= 2**32 for s in args.seeds)
        or any(not 0 < f <= 1 for f in args.fractions)
    ):
        parser.error(
            "Use >=10000 steps, even positive matches, unique valid seeds and fractions in (0,1]"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    snapshots = args.output / "configs"
    snapshots.mkdir()
    shutil.copytree(
        Path("src/octane"),
        args.output / "source_snapshot",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copy2("uv.lock", args.output / "uv.lock")
    configs = {}
    for condition in ("simple", "shaped"):
        content = (Path("configs") / f"{condition}.toml").read_text()
        (snapshots / f"{condition}.toml").write_text(content)
        configs[condition] = hashlib.sha256(content.encode()).hexdigest()
    plan = {
        "created_utc": datetime.now(UTC).isoformat(),
        "timesteps": args.timesteps,
        "seeds": args.seeds,
        "matches": args.matches,
        "seconds": args.seconds,
        "validation_seed": args.validation_seed,
        "checkpoint_fractions": args.fractions,
        "config_sha256": configs,
        "selection": (
            "Among trained validation checkpoints: max win rate; then goal difference; then "
            "earliest. Step zero is diagnostic only."
        ),
        "validation_schedule": schedule(args.matches, args.validation_seed, "validation"),
        "test_accessed": False,
    }
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    manifest = {"jobs": []}
    curve_path = args.output / "learning_curve.csv"
    writer = None
    with curve_path.open("w", newline="") as curve:
        for seed in args.seeds:
            for condition in ("simple", "shaped"):
                name = f"{condition}-seed-{seed}"
                config = snapshots / f"{condition}.toml"
                config_values = tomllib.loads(config.read_text())
                keep = math.ceil(args.timesteps / config_values["checkpoint_every"]) + 3
                before = set(Path("runs").glob(condition + "-*"))
                print(f"Training {name}: {args.timesteps:,} steps", flush=True)
                run_command(
                    [
                        "octane.train",
                        "--config",
                        str(config),
                        "--seed",
                        str(seed),
                        "--timesteps",
                        str(args.timesteps),
                        "--device",
                        args.device,
                        "--keep-checkpoints",
                        str(keep),
                    ],
                    args.output / f"{name}-train.log",
                )
                candidates = set(Path("runs").glob(condition + "-*")) - before
                if len(candidates) != 1:
                    raise RuntimeError(
                        "Cannot identify training output; avoid concurrent Octane training"
                    )
                run = candidates.pop()
                summary = json.loads((run / "summary.json").read_text())
                if summary["status"] != "complete":
                    raise RuntimeError(f"Training incomplete: {run}")
                job = {
                    "condition": condition,
                    "seed": seed,
                    "run": str(run.resolve()),
                    "summary": summary,
                    "evaluations": [],
                }
                manifest["jobs"].append(job)
                (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
                checkpoints = checkpoint_schedule(
                    list((run / "checkpoints").iterdir()), args.fractions, args.timesteps
                )
                for checkpoint in checkpoints:
                    step = int(checkpoint.name)
                    evaluation = args.output / "evaluations" / name / str(step)
                    print(f"Validating {name} at {step:,} steps", flush=True)
                    command = [
                        "octane.evaluate",
                        "--checkpoint",
                        str(checkpoint),
                        "--matches",
                        str(args.matches),
                        "--seconds",
                        str(args.seconds),
                        "--seed",
                        str(args.validation_seed),
                        "--output",
                        str(evaluation),
                    ]
                    if checkpoint == checkpoints[-1]:
                        command.append("--record")
                    run_command(command, args.output / f"{name}-eval-{step}.log")
                    result = json.loads((evaluation / "summary.json").read_text())
                    targets = [0, *(math.ceil(f * args.timesteps) for f in args.fractions)]
                    nominal = min(targets, key=lambda target: abs(target - step))
                    row = {
                        "condition": condition,
                        "training_seed": seed,
                        "timesteps": nominal,
                        "actual_timesteps": step,
                        "split": "validation",
                        **result,
                    }
                    if writer is None:
                        writer = csv.DictWriter(curve, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    curve.flush()
                    job["evaluations"].append(
                        {
                            "checkpoint": str(checkpoint.resolve()),
                            "output": str(evaluation.resolve()),
                            **result,
                        }
                    )
                    (args.output / "manifest.json").write_text(
                        json.dumps(manifest, indent=2) + "\n"
                    )
                    print(
                        f"  win rate={result['win_rate']:.1%}, goal difference="
                        f"{result['average_goal_difference']:.2f}",
                        flush=True,
                    )
    write_plots(args.output)
    print(f"Experiment finished: {args.output}", flush=True)


if __name__ == "__main__":
    main()
