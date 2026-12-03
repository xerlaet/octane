"""Matched-exposure comparisons of drill allocation and source-policy rehearsal."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from octane.development import evaluate, schedule, write_json
from octane.interceptions import evaluate as evaluate_air
from octane.interceptions import schedule as air_schedule
from octane.practice import complete_selection
from octane.shooting_suite import evaluate as evaluate_ground
from octane.shooting_suite import schedule as ground_schedule


def read(path):
    return json.loads(Path(path).read_text())


def verify_selection(selection):
    path = Path(selection["checkpoint"])
    if hashlib.sha256((path / "PPO_POLICY.pt").read_bytes()).hexdigest() != selection["sha256"]:
        raise ValueError("Policy checksum mismatch")
    return path


def prepare(args):
    if args.plan.exists() or args.output.exists() or args.results.exists():
        raise ValueError("Plan and output paths must be new")
    if (
        args.transitions < args.rollout
        or args.transitions % args.rollout
        or args.transitions % 5
        or args.workers < 8
        or args.validation_matches < 2
        or args.final_matches < 2
        or args.validation_matches % 2
        or args.final_matches % 2
        or min(args.match_seconds, args.final_seconds) <= 0
        or args.arm_minutes <= 10
        or args.rollout < 256
        or args.seed < 0
        or args.namespace < 0
    ):
        raise ValueError(
            "Use full rollouts, exposure divisible by five, >=8 arenas and paired matches"
        )
    source = read(args.selection)
    verify_selection(source)
    validation = schedule(args.seed, args.namespace, args.validation_matches)
    final = schedule(args.seed, args.namespace + 1, args.final_matches)
    for entries, offset, count in [
        (validation, 2, args.validation_matches),
        (final, 3, args.final_matches),
    ]:
        entries.extend(
            {**row, "opponent": "current_best"}
            for row in schedule(args.seed, args.namespace + offset, count)
            if row["opponent"] == "old_shaped_101"
        )
    scenes = {}
    for phase, air, ground, varied, pairs in [
        ("validation", 4, 5, 8, 8),
        ("final", 6, 7, 9, 16),
    ]:
        scenes[phase] = {
            "air": air_schedule(args.seed, args.namespace + air, pairs, profile="jump_shot_v1"),
            "ground": ground_schedule(
                args.seed, args.namespace + ground, 12 if phase == "validation" else 24
            ),
            "varied_air": air_schedule(
                args.seed, args.namespace + varied, pairs, profile="jump_shot_varied_v1"
            ),
        }
    historical = read("results/reward-study/frozen_selection.json")
    old = next(
        row
        for row in historical["selected"]
        if row["condition"] == "shaped" and row["training_seed"] == 101
    )
    verify_selection(old)
    anchors = [
        "results/stability-soak-20261201/training/selection.json",
        "results/shooting-20261201/control/selection.json",
        "results/practice-native-20261201/selection.json",
    ]
    for path in anchors:
        verify_selection(read(path))
    plan = {
        "status": "prepared",
        "prepared_utc": datetime.now(UTC).isoformat(),
        "question": (
            "Does increasing varied jump drill allocation retain skills and improve match "
            "play at matched joint exposure?"
        ),
        "hypothesis": (
            "More varied jump practice improves retention/generalization, with a possible "
            "ground-play tradeoff."
        ),
        "source": source,
        "old_evaluation_policy": old,
        "output": str(args.output.resolve()),
        "results": str(args.results.resolve()),
        "seed": args.seed,
        "namespace": args.namespace,
        "arms": {"control": 0.1, "more_drills": 0.25},
        "arena_counts": {
            "control": max(1, round(args.workers * 0.1)),
            "more_drills": max(1, round(args.workers * 0.25)),
        },
        "arm_order": ["control", "more_drills"],
        "joint_transitions_each": args.transitions,
        "workers": args.workers,
        "rollout": args.rollout,
        "device": args.device,
        "arm_minutes": args.arm_minutes,
        "total_minutes": 2 * args.arm_minutes + 30,
        "league_anchors": {str(Path(p).resolve()): read(p) for p in anchors},
        "validation": validation,
        "validation_seconds": args.match_seconds,
        "final": final,
        "final_seconds": args.final_seconds,
        "scenes": scenes,
        "matched": (
            "source actor/critic, fresh optimizers, seed, joint transitions, architecture, "
            "rewards, league anchors/refresh opportunities, validation opportunities, "
            "schedules, action repeat and input delay"
        ),
        "changed": (
            "drill arena fraction only; drill resets remain 50% classic/50% varied; normal "
            "arenas use shooting starts"
        ),
        "selection": (
            "Existing jump/ground gates, then match win rate, varied airborne contacts, GD, "
            "contact rate; baseline eligible; earlier tie. Preferred arm chosen ONLY from "
            "validation before any final is opened."
        ),
        "gates": (
            "classic airborne contact >=50%, classic airborne goals >=25%, varied contact "
            ">=25%, ground goals >= initialization minus one of 24"
        ),
        "assessment": (
            "source + both frozen arm selections on identical fresh complete-match and skill "
            "schedules; final never reselects"
        ),
        "limits": (
            "One paired training seed, conditional on a previously selected source; no "
            "across-seed uncertainty/significance. Matched joint exposure does not imply "
            "matched learner samples or drill transition shares. Training opponents evolve "
            "with each arm. Source is also a league anchor, not an unseen opponent. All-Star "
            "is not available in RocketSim. Fixed arm order prevents parallel GPU contention,"
            " but timing is not a speed comparison."
        ),
        "deployment": "No automatic pointer change; current overnight selection remains preserved",
    }
    if args.rehearsal_data:
        plan.update(
            question=(
                "Does source-policy rehearsal preserve jumping while PPO improves match strength?"
            ),
            hypothesis=(
                "A source-distribution KL penalty on saved ground/classic/varied observations"
                " reduces behavior loss during PPO."
            ),
            arms={"control": 0.1, "rehearsal": 0.1},
            arena_counts={
                "control": round(args.workers * 0.1),
                "rehearsal": round(args.workers * 0.1),
            },
            arm_order=["control", "rehearsal"],
            changed=(
                "Auxiliary source-policy rehearsal KL coefficient only: control0 versus "
                "treatment0.1; both use six/64 drill arenas."
            ),
            rehearsal={
                "data": str(args.rehearsal_data.resolve()),
                "sha256": hashlib.sha256(args.rehearsal_data.read_bytes()).hexdigest(),
                "coefficient": 0.1,
                "batch": 256,
                "definition": (
                    "KL(source probabilities || current policy) on fixed training-only "
                    "states; no forced jump actions or scripted labels"
                ),
            },
        )
        if read(args.rehearsal_data.with_suffix(".json"))["source"]["sha256"] != source["sha256"]:
            raise ValueError("Rehearsal source differs from initialization")
    if args.cutoff_utc:
        plan["cutoff_utc"] = args.cutoff_utc
    write_json(args.plan, plan)
    print(
        json.dumps(
            {
                k: plan[k]
                for k in ["question", "arena_counts", "joint_transitions_each", "total_minutes"]
            }
        )
    )


def arm_command(plan, name):
    root, results = Path(plan["output"]), Path(plan["results"])
    command = [
        sys.executable,
        "-m",
        "octane.practice",
        "--initialize",
        plan["source"]["checkpoint"],
        "--output",
        str(root / name),
        "--results",
        str(results / name),
        "--seed",
        str(plan["seed"]),
        "--namespace",
        str(plan["namespace"]),
        "--device",
        plan["device"],
        "--collector",
        "native",
        "--workers",
        str(plan["workers"]),
        "--sim-threads",
        "8",
        "--rollout",
        str(plan["rollout"]),
        "--benchmark-repeats",
        "1",
        "--league",
        "--strong-validation",
        "--jump-validation",
        "--start-profile",
        "jump_shot_varied_v1",
        "--reward-profile",
        "development_v1",
        "--drill-fraction",
        str(plan["arms"][name]),
        "--max-transitions",
        str(plan["joint_transitions_each"]),
        "--evaluate-every-transitions",
        str(plan["joint_transitions_each"] // 5),
        "--snapshot-every-transitions",
        str(plan["joint_transitions_each"] // 10),
        "--train-minutes",
        str(plan["arm_minutes"] - 10),
        "--minutes",
        str(plan["arm_minutes"]),
        "--reserve-minutes",
        "5",
        "--checkpoint-seconds",
        "120",
        "--keep-recent-recoveries",
        "6",
        "--keep-every-recoveries",
        "30",
        "--defer-final",
        "--validation-matches",
        str(len(plan["validation"]) // 3),
        "--validation-seconds",
        str(plan["validation_seconds"]),
        "--final-matches",
        str(len(plan["final"]) // 3),
        "--final-seconds",
        str(plan["final_seconds"]),
        "--league-anchors",
        *plan["league_anchors"],
    ]
    if plan.get("rehearsal"):
        command.extend(
            [
                "--rehearsal-data",
                plan["rehearsal"]["data"],
                "--rehearsal-coefficient",
                str(0.0 if name == "control" else plan["rehearsal"]["coefficient"]),
            ]
        )
    return command


def verify_matches(result, entries):
    if not result["complete"] or len(result["matches"]) != len(entries):
        raise ValueError("Incomplete final assessment")
    for row, expected in zip(result["matches"], entries, strict=True):
        if any(row[key] != expected[key] for key in ("opponent", "match", "seed", "policy_team")):
            raise ValueError("Final match identity mismatch")


def run(plan_path):
    import torch

    torch.set_num_threads(1)
    plan = read(plan_path)
    root, results = Path(plan["output"]), Path(plan["results"])
    if plan["status"] != "prepared" or root.exists() or results.exists():
        raise ValueError("Plan already started or output paths exist; preserve them")
    verify_selection(plan["source"])
    verify_selection(plan["old_evaluation_policy"])
    if plan.get("rehearsal"):
        replay = plan["rehearsal"]
        if hashlib.sha256(Path(replay["data"]).read_bytes()).hexdigest() != replay["sha256"]:
            raise ValueError("Rehearsal dataset changed since preparation")
    for path, selection in plan["league_anchors"].items():
        if read(path) != selection:
            raise ValueError("League anchor selection changed since preparation")
        verify_selection(selection)
    if plan["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; run with host GPU visibility")
    root.mkdir(parents=True)
    results.mkdir(parents=True)
    started = time.monotonic()
    deadline = started + plan["total_minutes"] * 60
    if plan.get("cutoff_utc"):
        remaining = (datetime.fromisoformat(plan["cutoff_utc"]) - datetime.now(UTC)).total_seconds()
        if remaining <= 0:
            raise TimeoutError("Absolute video-window cutoff already reached")
        deadline = min(deadline, started + remaining)
    plan.update(status="running", started_utc=datetime.now(UTC).isoformat())
    write_json(plan_path, plan)
    write_json(root / "plan.json", plan)
    write_json(results / "plan.json", plan)
    selections = {}
    try:
        for name in plan["arm_order"]:
            command = arm_command(plan, name)
            write_json(results / f"command-{name}.json", command)
            print("START_ARM " + name, flush=True)
            with (root / f"{name}.log").open("w") as log:
                subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=max(1, min(plan["arm_minutes"] * 60 + 60, deadline - time.monotonic())),
                    env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                )
            summary = read(results / name / "summary.json")
            if summary["status"] != "selection_frozen" or not summary["transition_target_met"]:
                raise RuntimeError(f"{name} did not complete matched exposure; no matched claim")
            selections[name] = read(results / name / "selection.json")
            verify_selection(selections[name])
            metadata = read(root / name / "metadata.json")
            if (
                metadata["validation"] != plan["validation"]
                or metadata["final_schedule"] != plan["final"]
                or metadata["scene_schedules"] != plan["scenes"]
            ):
                raise ValueError("Actual schedules differ from plan")
            if summary["progress"]["transitions"] != plan["joint_transitions_each"]:
                raise ValueError("Actual joint exposure differs from plan")
            print("FROZEN_ARM " + name, flush=True)
        # Choose the practical candidate before opening any new final outcomes.
        baseline = read(root / "control" / "validation-baseline.json")
        preferred, score = "source", complete_selection(baseline, plan["validation"])
        for name in plan["arm_order"]:
            candidate_score = tuple(selections[name]["validation_score"])
            if candidate_score > score:
                preferred, score = name, candidate_score
        preferred_selection = plan["source"] if preferred == "source" else selections[preferred]
        write_json(results / "frozen_selections.json", selections)
        write_json(results / "recommended_selection.json", preferred_selection)
        write_json(
            results / "recommendation.json",
            {
                "preferred": preferred,
                "validation_score": score,
                "frozen_before_final": True,
                "rule": plan["selection"],
            },
        )
        for name in plan["arm_order"]:
            metadata = read(root / name / "metadata.json")
            metadata.update(final_accessed=True, final_accessed_by="curriculum_experiment")
            write_json(root / name / "metadata.json", metadata)
            write_json(results / name / "metadata.json", metadata)
        write_json(
            results / "assessment_access.json", {"final_started_utc": datetime.now(UTC).isoformat()}
        )
        assessed, match_rows, skill_rows = {}, [], []
        for name, selection in {"source": plan["source"], **selections}.items():
            path = verify_selection(selection)
            result = evaluate(
                path,
                plan["old_evaluation_policy"]["checkpoint"],
                plan["final"],
                plan["final_seconds"],
                deadline=deadline,
                shot_metrics=True,
                opponent_checkpoints={"current_best": plan["source"]["checkpoint"]},
                destination=results / name / "replays",
                record=name == preferred,
            )
            write_json(results / f"final-{name}.json", result)
            verify_matches(result, plan["final"])
            match_rows.extend({"policy": name, **row} for row in result["matches"])
            assessed[name] = {"matches": result["summary"]}
            for skill, trials in plan["scenes"]["final"].items():
                if time.monotonic() >= deadline:
                    raise TimeoutError("Deadline before final skill assessment")
                value = (evaluate_ground if skill == "ground" else evaluate_air)(path, trials)
                write_json(results / f"{skill}-{name}.json", value)
                if not value["complete"]:
                    raise ValueError("Incomplete final skill assessment")
                assessed[name][skill] = value["summary"]
                skill_rows.append({"policy": name, "skill": skill, **value["summary"]})
            print("ASSESS " + json.dumps({name: assessed[name]}), flush=True)
        for filename, rows in [
            ("match_outcomes.csv", match_rows),
            ("skill_summary.csv", skill_rows),
        ]:
            with (results / filename).open("w") as file:
                fields = list(dict.fromkeys(key for row in rows for key in row))
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        summary = {
            "status": "complete",
            "workflow_seconds": time.monotonic() - started,
            "matched_joint_exposure": True,
            "results": assessed,
            "selections": selections,
            "preferred_before_final": preferred,
            "limits": plan["limits"],
        }
        write_json(results / "summary.json", summary)
        write_json(root / "summary.json", summary)
        plan["status"] = "complete"
        print("COMPLETE " + json.dumps(summary), flush=True)
    except BaseException as exc:
        plan["status"] = "failed"
        write_json(
            results / "failure.json",
            {
                "type": type(exc).__name__,
                "message": str(exc),
                "elapsed_seconds": time.monotonic() - started,
            },
        )
        raise
    finally:
        write_json(plan_path, plan)
        write_json(root / "plan.json", plan)
        write_json(results / "plan.json", plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/curriculum-20261202"))
    parser.add_argument("--results", type=Path, default=Path("results/curriculum-20261202"))
    parser.add_argument(
        "--selection", type=Path, default=Path("results/overnight-20261201/selection.json")
    )
    parser.add_argument("--seed", type=int, default=116101)
    parser.add_argument("--namespace", type=int, default=2026122000)
    parser.add_argument("--transitions", type=int, default=335544320)
    parser.add_argument("--rollout", type=int, default=32768)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--arm-minutes", type=float, default=150)
    parser.add_argument("--validation-matches", type=int, default=12)
    parser.add_argument("--final-matches", type=int, default=24)
    parser.add_argument("--match-seconds", type=float, default=180)
    parser.add_argument("--final-seconds", type=float, default=300)
    parser.add_argument("--rehearsal-data", type=Path)
    parser.add_argument("--cutoff-utc", help="Timezone-aware absolute workflow deadline")
    args = parser.parse_args()
    if args.prepare:
        prepare(args)
    else:
        run(args.plan)


if __name__ == "__main__":
    main()
