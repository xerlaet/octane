"""Refine a jump-capable initialization with PPO and ground/aerial selection gates."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from octane.development import evaluate, write_json
from octane.interceptions import evaluate as evaluate_air
from octane.interceptions import schedule as air_schedule
from octane.practice_runtime import verified_recovery
from octane.shooting_suite import evaluate as evaluate_ground
from octane.shooting_suite import schedule as ground_schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initialize", type=Path)
    parser.add_argument("--assess-only", action="store_true")
    parser.add_argument("--training-root", type=Path, action="append", default=[])
    parser.add_argument(
        "--baseline-selection",
        type=Path,
        default=Path("results/stability-soak-20261201/training/selection.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument(
        "--campaign", type=Path, default=Path("results/aerial-development-20261201/campaign.json")
    )
    parser.add_argument("--seed", type=int, default=102101)
    parser.add_argument("--namespace", type=int, default=2026121300)
    parser.add_argument("--train-minutes", type=float, default=20)
    parser.add_argument("--drill-fraction", type=float, default=0.1)
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.assess_only:
        root, results = args.output.resolve(), args.results.resolve()
        plan = json.loads((results / "plan.json").read_text())
        roots = [root / "training", *[p.resolve() for p in args.training_root]]
        started = time.monotonic()
        assess(root, results, roots, plan, started + args.minutes * 60, started)
        return
    if args.initialize is None:
        parser.error("Use --initialize for a new pilot or --assess-only for existing runs")
    if args.output.exists() or args.results.exists():
        parser.error("Use new paths")
    campaign = json.loads(args.campaign.read_text())
    remaining = (
        datetime.fromisoformat(campaign["deadline_utc"]) - datetime.now(UTC)
    ).total_seconds()
    if remaining < args.minutes * 60:
        parser.error("Insufficient time before the declared overnight preparation deadline")
    verified_recovery(args.initialize)
    root, results = args.output.resolve(), args.results.resolve()
    root.mkdir(parents=True)
    results.mkdir(parents=True)
    baseline = json.loads(args.baseline_selection.read_text())
    baseline_path = Path(baseline["checkpoint"])
    assert (
        hashlib.sha256((baseline_path / "PPO_POLICY.pt").read_bytes()).hexdigest()
        == baseline["sha256"]
    )
    va = air_schedule(args.seed, args.namespace + 4, 8, profile="jump_shot_v1")
    vg = ground_schedule(args.seed, args.namespace + 5, 12)
    fa = air_schedule(args.seed, args.namespace + 6, 16, profile="jump_shot_v1")
    fg = ground_schedule(args.seed, args.namespace + 7, 24)
    command = [
        sys.executable,
        "-m",
        "octane.practice",
        "--initialize",
        str(args.initialize.resolve()),
        "--baseline-selection",
        str(args.baseline_selection.resolve()),
        "--output",
        str(root / "training"),
        "--results",
        str(results / "training"),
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
        "32768",
        "--benchmark-repeats",
        "1",
        "--league",
        "--league-anchors",
        str(args.baseline_selection.resolve()),
        "results/shooting-20261201/control/selection.json",
        "results/practice-native-20261201/selection.json",
        "--strong-validation",
        "--start-profile",
        "jump_shot_v1",
        "--drill-fraction",
        str(args.drill_fraction),
        "--train-minutes",
        str(args.train_minutes),
        "--minutes",
        str(args.minutes - 3),
        "--reserve-minutes",
        "3",
        "--validation-matches",
        "8",
        "--validation-seconds",
        "120",
        "--final-matches",
        "12",
        "--final-seconds",
        "180",
        "--evaluate-every-seconds",
        "240",
        "--snapshot-every-transitions",
        "2000000",
        "--checkpoint-seconds",
        "60",
        "--keep-recent-recoveries",
        "4",
        "--keep-every-recoveries",
        "10",
        "--defer-final",
    ]
    plan = {
        "campaign": str(args.campaign.resolve()),
        "purpose": (
            "PPO recovery of full-match strength after useful jump-shot imitation; no "
            "automatic deployment"
        ),
        "initialization": str(args.initialize.resolve()),
        "initialization_sha256": hashlib.sha256(
            (args.initialize / "PPO_POLICY.pt").read_bytes()
        ).hexdigest(),
        "baseline": baseline,
        "seed": args.seed,
        "namespace": args.namespace,
        "workflow_minutes_cap": args.minutes,
        "active_minutes_cap": args.train_minutes,
        "drill_fraction": args.drill_fraction,
        "command": command,
        "validation_air": va,
        "validation_ground": vg,
        "final_air": fa,
        "final_ground": fg,
        "match_protocol": (
            "8x120s/opponent validation; 12x180s/opponent final; namespaces base..base+3; "
            "chaser/old shaped/strong ground baseline"
        ),
        "candidate_gate": (
            ">=50% airborne contacts, >=25% goals after airborne contact; ground shooting "
            "goals >= baseline-1; match wins >= baseline-2/24; GD >= baseline-0.5"
        ),
        "ranking": (
            "eligible candidates: airborne goals, then match win rate, GD, airborne contacts;"
            " earliest tie; fallback strong ground baseline"
        ),
        "selection_integrity": (
            "all matching/full latest candidates evaluated on declared validation only; "
            "freeze before new final matches and trials"
        ),
        "overnight_started": False,
    }
    write_json(results / "plan.json", plan)
    write_json(root / "plan.json", plan)
    started = time.monotonic()
    deadline = started + args.minutes * 60
    with (root / "training.log").open("w") as log:
        subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=max(1, deadline - time.monotonic()),
            env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        )
    training = root / "training"
    child_summary = json.loads((training / "summary.json").read_text())
    if child_summary["status"] == "interrupted":
        interrupted = {
            "status": "interrupted",
            "training_progress": child_summary["progress"],
            "latest_checkpoint": child_summary["latest_checkpoint"],
            "final_accessed": False,
            "overnight_started": False,
        }
        write_json(results / "summary.json", interrupted)
        write_json(root / "summary.json", interrupted)
        return
    assess(root, results, [training], plan, deadline, started)


def assess(root, results, training_roots, plan, deadline, started):
    """Merge validation from interrupted continuations before accessing final data."""
    training = training_roots[-1]
    baseline = plan["baseline"]
    baseline_path = Path(baseline["checkpoint"])
    va, vg, fa, fg = (
        plan[k] for k in ("validation_air", "validation_ground", "final_air", "final_ground")
    )
    metadata_records = [json.loads((p / "metadata.json").read_text()) for p in training_roots]
    for record in metadata_records:
        if record.get("final_accessed"):
            raise ValueError(
                "Final schedule already accessed; preserve results and use a new protocol"
            )
        for key in ("validation", "final_schedule", "opponent_checkpoints"):
            if record[key] != metadata_records[0][key]:
                raise ValueError(f"Continuation {key} differs")
    write_json(
        results / "assessment_plan.json",
        {
            "training_roots": list(map(str, training_roots)),
            "original_plan_sha256": hashlib.sha256(
                (results / "plan.json").read_bytes()
            ).hexdigest(),
            "minutes_cap": (deadline - started) / 60,
            "rules": plan["candidate_gate"] + "; " + plan["ranking"],
            "final_accessed": False,
        },
    )
    metadata = json.loads((training / "metadata.json").read_text())
    old = metadata["old_checkpoint"]["checkpoint"]
    base_match = json.loads((training_roots[0] / "validation-baseline.json").read_text())
    base_air = evaluate_air(baseline_path, va)
    base_ground = evaluate_ground(baseline_path, vg)
    write_json(
        results / "validation-source.json",
        {"matches": base_match, "air": base_air, "ground": base_ground},
    )
    best, best_score = baseline_path, (-1, -1, -1, -1)
    records = []
    seen = {plan["baseline"]["sha256"]}
    paths = [p for folder in training_roots for p in folder.glob("validation-*.json")]
    for path in sorted(paths, key=lambda p: p.stat().st_mtime):
        if path.name == "validation-baseline.json":
            continue
        matches = json.loads(path.read_text())
        candidate = Path(matches["checkpoint"])
        if not matches["complete"]:
            continue
        digest = hashlib.sha256((candidate / "PPO_POLICY.pt").read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        if time.monotonic() > deadline - 120:
            raise TimeoutError("Aerial PPO validation reserve exhausted")
        air = evaluate_air(candidate, va)
        ground = evaluate_ground(candidate, vg)
        a, g, m, b = air["summary"], ground["summary"], matches["summary"], base_match["summary"]
        eligible = (
            a["airborne_success_rate"] >= 0.5
            and a["goals_after_airborne_contact"] >= 0.25 * a["trials"]
            and g["goals"] >= base_ground["summary"]["goals"] - 1
            and m["wins"] >= b["wins"] - 2
            and m["average_goal_difference"] >= b["average_goal_difference"] - 0.5
        )
        score = (
            a["goals_after_airborne_contact"],
            m["win_rate"],
            m["average_goal_difference"],
            a["airborne_contacts"],
        )
        if eligible and score > best_score:
            best, best_score = candidate, score
        record = {
            "checkpoint": str(candidate),
            "eligible": eligible,
            "matches": matches,
            "air": air,
            "ground": ground,
        }
        records.append(record)
        write_json(results / "validation_candidates.json", records)
        print(
            "CANDIDATE "
            + json.dumps(
                {
                    "checkpoint": str(candidate),
                    "eligible": eligible,
                    "air": a,
                    "ground": g,
                    "matches": m,
                }
            ),
            flush=True,
        )
    selection = {
        "checkpoint": str(best),
        "sha256": hashlib.sha256((best / "PPO_POLICY.pt").read_bytes()).hexdigest(),
        "frozen_before_final": True,
        "rule": plan["candidate_gate"] + "; " + plan["ranking"],
        "baseline": baseline,
        "validation_score": best_score,
        "selected_is_source": best == baseline_path,
    }
    write_json(results / "selection.json", selection)
    metadata["final_accessed"] = True
    metadata["final_accessed_by"] = "aerial_ppo"
    for folder, record in zip(training_roots, metadata_records, strict=True):
        record["final_accessed"] = True
        record["final_accessed_by"] = "aerial_ppo"
        write_json(folder / "metadata.json", record)
        exported = results / folder.name / "metadata.json"
        if exported.exists():
            write_json(exported, record)
    final_results = {}
    for name, checkpoint in [("source", baseline_path), ("selected", best)]:
        if name == "selected" and best == baseline_path:
            final_results[name] = final_results["source"]
            continue
        matches = evaluate(
            checkpoint,
            old,
            metadata["final_schedule"],
            180,
            deadline=deadline,
            opponent_checkpoints=metadata["opponent_checkpoints"],
            destination=results / name / "replays",
            record=name == "selected",
            shot_metrics=True,
        )
        if not matches["complete"]:
            raise TimeoutError("Aerial PPO final incomplete")
        air = evaluate_air(checkpoint, fa)
        ground = evaluate_ground(checkpoint, fg)
        write_json(
            results / f"final-{name}.json", {"matches": matches, "air": air, "ground": ground}
        )
        final_results[name] = {
            "matches": matches["summary"],
            "air": air["summary"],
            "ground": ground["summary"],
        }
    summary = {
        "status": "complete",
        "workflow_seconds": time.monotonic() - started,
        "selection": selection,
        "results": final_results,
        "training_progress": json.loads((training / "summary.json").read_text())["progress"],
        "note": (
            "one-lineage exploratory development; profiles/schedules consumed; final did not "
            "reselect checkpoints"
        ),
        "overnight_started": False,
    }
    write_json(results / "summary.json", summary)
    write_json(root / "summary.json", summary)
    print("COMPLETE " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
