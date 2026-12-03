"""Prepare or explicitly launch a bounded, recoverable overnight practice campaign."""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from octane.practice_runtime import atomic_json, verified_recovery
from octane.shooting import START_PROFILES


def command(plan, checkpoint=None, remaining_minutes=None, suffix=""):
    config = plan["config"]
    result = [
        sys.executable,
        "-m",
        "octane.practice",
        "--resume" if checkpoint else "--initialize",
        str(checkpoint or plan["source"]["checkpoint"]),
        "--output",
        plan["output"] + suffix,
        "--results",
        plan["results"] + suffix,
        "--league",
        "--strong-validation",
    ]
    for name, value in config.items():
        if name == "minutes" and remaining_minutes is not None:
            value = remaining_minutes
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            if value:
                result.append(flag)
        elif isinstance(value, list):
            result.extend([flag, *map(str, value)])
        else:
            result.extend([flag, str(value)])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("configs/overnight-20261201.json"))
    parser.add_argument("--pilots", type=Path, default=Path("results/league-pilots-20261201"))
    parser.add_argument(
        "--selection",
        type=Path,
        help="Optional validated continuation selection, e.g. completed stability soak",
    )
    parser.add_argument(
        "--profile",
        choices=START_PROFILES,
        help="Explicit profile for a validated aerial follow-up",
    )
    parser.add_argument(
        "--baseline-selection",
        type=Path,
        help="Keep a proven ground policy eligible alongside an aerial initialization",
    )
    parser.add_argument(
        "--league-anchors",
        type=Path,
        nargs="+",
        help="Explicit preserved training opponent selections",
    )
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.prepare:
        if args.run or args.resume or args.plan.exists():
            parser.error("Prepare a new plan separately from launch/recovery")
        pilots = json.loads((args.pilots / "summary.json").read_text())
        if pilots["status"] != "complete":
            parser.error("Pilots must complete before preparation")
        arm = "interception" if pilots["interception_promoted"] else "ground"
        source = (
            json.loads(args.selection.read_text()) if args.selection else pilots["selections"][arm]
        )
        if not source.get("frozen_before_final"):
            parser.error("Source selection must have frozen before its final assessment")
        plan = {
            "status": "prepared",
            "prepared_utc": datetime.now(UTC).isoformat(),
            "source": source,
            "source_selection_override": str(args.selection.resolve()) if args.selection else None,
            "pilot_results": str(args.pilots.resolve()),
            "profile_decision": pilots["interception_gate"],
            "output": str(Path("runs/overnight-20261201").resolve()),
            "results": str(Path("results/overnight-20261201").resolve()),
            "config": {
                "seed": 96101,
                "namespace": 2026120700,
                "device": "cuda",
                "collector": "native",
                "workers": 64,
                "sim_threads": 8,
                "rollout": 32768,
                "benchmark_repeats": 1,
                "start_profile": args.profile or pilots["recommended_profile"],
                "reward_profile": "development_v1",
                "jump_validation": (args.profile or pilots["recommended_profile"]).startswith(
                    "jump_shot"
                ),
                "train_minutes": 450,
                "minutes": 480,
                "reserve_minutes": 15,
                "checkpoint_seconds": 120,
                "evaluate_every_seconds": 900,
                "keep_recent_recoveries": 6,
                "keep_every_recoveries": 30,
                "validation_matches": 12,
                "validation_seconds": 180,
                "final_matches": 24,
                "final_seconds": 300,
            },
            "budget_note": (
                "480 wall minutes from first launch, including interruptions; cumulative "
                "active training <=450 minutes; final reserve 15 minutes; safe boundaries may"
                " overrun slightly"
            ),
            "evaluation_note": (
                "fresh match namespaces 2026120700..2026120703, optional scene namespaces "
                "2026120704..2026120707; current_best is the source regression opponent, not "
                "an unseen opponent; final never selects checkpoints"
            ),
            "recovery_note": (
                "new run directory per resume; models/optimizers/league/RNG restored, "
                "episodes restart; interrupted time counts against original deadline"
            ),
        }
        if args.league_anchors:
            plan["config"]["league_anchors"] = [str(p.resolve()) for p in args.league_anchors]
        if args.baseline_selection:
            plan["config"]["baseline_selection"] = str(args.baseline_selection.resolve())
        atomic_json(args.plan, plan)
    else:
        plan = json.loads(args.plan.read_text())
    if plan.get("status") == "superseded":
        parser.error(f"Prepared plan superseded; use --plan {plan['superseded_by']}")
    digest = hashlib.sha256(
        (Path(plan["source"]["checkpoint"]) / "PPO_POLICY.pt").read_bytes()
    ).hexdigest()
    if digest != plan["source"]["sha256"]:
        raise ValueError("Overnight source checksum mismatch")
    checkpoint, remaining, suffix = None, None, ""
    if args.resume:
        if not args.run or not plan.get("started_utc"):
            parser.error("Recovery needs --run and a previously started campaign")
        checkpoint = args.resume.resolve()
        recovery = verified_recovery(checkpoint)
        if recovery["settings"]["validation_namespace"] != plan["config"]["namespace"]:
            raise ValueError("Checkpoint is from a different campaign")
        remaining = (
            plan["config"]["minutes"]
            - (datetime.now(UTC) - datetime.fromisoformat(plan["started_utc"])).total_seconds() / 60
        )
        if remaining <= plan["config"]["reserve_minutes"]:
            parser.error("Eight-hour deadline has insufficient time remaining")
        suffix = "-resume-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    elif args.run and plan.get("started_utc"):
        parser.error("Campaign already started; use --resume with its latest recovery")
    launch = command(plan, checkpoint, remaining, suffix)
    print(json.dumps({"command": launch, "will_launch": args.run}, indent=2), flush=True)
    if args.run:
        if not plan.get("started_utc"):
            plan["started_utc"] = datetime.now(UTC).isoformat()
        plan["status"] = "started"
        atomic_json(args.plan, plan)
        plan["last_output"] = plan["output"] + suffix
        plan["last_results"] = plan["results"] + suffix
        atomic_json(args.plan, plan)
        try:
            subprocess.run(launch, check=True)
            summary = Path(plan["last_output"]) / "summary.json"
            plan["status"] = (
                json.loads(summary.read_text())["status"] if summary.exists() else "process_exited"
            )
        except BaseException:
            plan["status"] = "interrupted_or_failed"
            raise
        finally:
            atomic_json(args.plan, plan)


if __name__ == "__main__":
    main()
