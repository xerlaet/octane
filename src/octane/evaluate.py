"""Fixed-duration 1v1 matches, independent of the training episode rules."""

import argparse
import csv
import hashlib
import json
import math
import random
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from octane.environment import build_env
from octane.opponents import BallChaser
from octane.policy import SavedPolicy

TICKS_PER_SECOND = 120
ACTION_REPEAT = 8


def schedule(matches, seed, split):
    """Pair the same kickoff RNG stream with each assignment of blue/orange."""
    if matches < 1 or seed < 0 or split not in ("validation", "test"):
        raise ValueError("Need positive match count, nonnegative seed, validation/test split")
    namespace = 0 if split == "validation" else 1
    rows = []
    for i in range(matches):
        match_seed = int(np.random.SeedSequence([seed, namespace, i // 2]).generate_state(1)[0])
        rows.append({"match": i, "seed": match_seed, "policy_team": i % 2})
    return rows


def play_match(
    env, controller, opponent, seed, policy_team, seconds, overtime_seconds=0, observer=None
):
    """Clock advances only with physics, survives goals, and never uses reward as score.

    Reset only after goals. No no-touch reset. Time is quantized upward to one
    action (8/120 seconds). Ties at regulation end can use bounded sudden death;
    remaining ties are draws. This omits the real game's zero-second ball rule.
    """
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Match duration must be finite and positive")
    if not math.isfinite(overtime_seconds) or overtime_seconds < 0:
        raise ValueError("Overtime must be finite and nonnegative")
    if policy_team not in (0, 1):
        raise ValueError("Policy team must be 0 or 1")
    random.seed(seed)
    np.random.seed(seed)

    def reset_controllers():
        for actor in (controller, opponent):
            reset = getattr(actor, "reset", None)
            if reset is not None:
                reset()

    reset_controllers()
    observations = env.reset()
    scores = [0, 0]
    regulation_steps = math.ceil(seconds * TICKS_PER_SECOND / ACTION_REPEAT)
    overtime_steps = math.ceil(overtime_seconds * TICKS_PER_SECOND / ACTION_REPEAT)
    elapsed = 0
    overtime_played = False
    if observer:
        observer(env.state, 0, scores)
    for phase, budget in (("regulation", regulation_steps), ("overtime", overtime_steps)):
        if phase == "overtime":
            if scores[0] != scores[1] or not budget:
                break
            overtime_played = True
            reset_controllers()
            observations = env.reset()
            if observer:
                observer(env.state, elapsed * ACTION_REPEAT / TICKS_PER_SECOND, scores)
        for step in range(budget):
            actions = {}
            for agent, obs in observations.items():
                actor = controller if env.state.cars[agent].team_num == policy_team else opponent
                actions[agent] = actor.action(agent, env.state, obs)
            observations, _, terminated, truncated = env.step(actions)
            elapsed += 1
            if env.state.goal_scored:
                scores[env.state.scoring_team] += 1
            if observer:
                observer(env.state, elapsed * ACTION_REPEAT / TICKS_PER_SECOND, scores)
            if env.state.goal_scored:
                if phase == "overtime":
                    break
                if step + 1 < budget:
                    reset_controllers()
                    observations = env.reset()
                    if observer:
                        observer(env.state, elapsed * ACTION_REPEAT / TICKS_PER_SECOND, scores)
            elif any(terminated.values()) or any(truncated.values()):
                raise RuntimeError("Unexpected non-goal episode end in evaluation environment")
        if phase == "overtime":
            break
    goals_for, goals_against = scores[policy_team], scores[1 - policy_team]
    return {
        "goals_for": goals_for,
        "goals_against": goals_against,
        "goal_difference": goals_for - goals_against,
        "outcome": "win"
        if goals_for > goals_against
        else "loss"
        if goals_for < goals_against
        else "draw",
        "simulated_seconds": elapsed * ACTION_REPEAT / TICKS_PER_SECOND,
        "overtime_played": overtime_played,
    }


def summarize(rows):
    count = len(rows)
    if not count:
        raise ValueError("Cannot summarize zero matches")
    return {
        "matches": count,
        **{
            plural: sum(r["outcome"] == outcome for r in rows)
            for outcome, plural in (("win", "wins"), ("loss", "losses"), ("draw", "draws"))
        },
        "win_rate": sum(r["outcome"] == "win" for r in rows) / count,
        "average_goal_difference": float(np.mean([r["goal_difference"] for r in rows])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actor = parser.add_mutually_exclusive_group(required=True)
    actor.add_argument("--checkpoint", type=Path)
    actor.add_argument(
        "--scripted", action="store_true", help="Check the runner using two ball chasers"
    )
    parser.add_argument("--matches", type=int, default=10)
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--overtime-seconds", type=float, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--record", action="store_true", help="Save standalone browser match replays"
    )
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument(
        "--output", type=Path, help="New output directory; existing paths are refused"
    )
    args = parser.parse_args()
    if args.matches < 1 or args.seed < 0 or not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("Use positive matches/duration and a nonnegative seed")
    if not math.isfinite(args.overtime_seconds) or args.overtime_seconds < 0:
        parser.error("Overtime must be finite and nonnegative")
    output = args.output or Path("runs") / datetime.now(UTC).strftime("eval-%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)
    entries = schedule(args.matches, args.seed, args.split)
    metadata = {
        "split": args.split,
        "root_seed": args.seed,
        "seconds": args.seconds,
        "overtime_seconds": args.overtime_seconds,
        "schedule": entries,
        "checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else None,
        "opponent": "ball_chaser_v1",
        "policy": "checkpoint" if args.checkpoint else "ball_chaser_v1",
        "checkpoint_sha256": hashlib.sha256(
            (args.checkpoint / "PPO_POLICY.pt").read_bytes()
        ).hexdigest()
        if args.checkpoint
        else None,
        "rules": (
            "8-tick clock; reset on goal; bounded sudden death if requested; remaining ties draw"
        ),
    }
    (output / "schedule.json").write_text(json.dumps(metadata, indent=2) + "\n")
    env = build_env(evaluation=True)
    rows = []
    try:
        controller = (
            SavedPolicy(args.checkpoint, env, env.reset()) if args.checkpoint else BallChaser()
        )
        opponent = BallChaser()
        with (output / "matches.csv").open("w", newline="") as stream:
            writer = None
            for entry in entries:
                from octane.replay import ReplayRecorder

                recorder = ReplayRecorder(entry["policy_team"]) if args.record else None
                result = play_match(
                    env,
                    controller,
                    opponent,
                    entry["seed"],
                    entry["policy_team"],
                    args.seconds,
                    args.overtime_seconds,
                    observer=recorder,
                )
                if recorder:
                    recorder.save(
                        output / "replays" / f"match-{entry['match']:03d}",
                        {"label": metadata["policy"] + " vs ball chaser", **entry, **result},
                    )
                row = {"split": args.split, **entry, **result}
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                rows.append(row)
                print(
                    f"Match {entry['match'] + 1}/{args.matches}: "
                    f"{result['goals_for']}-{result['goals_against']} ({result['outcome']})"
                )
    finally:
        env.close()
    summary = summarize(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"output": str(output), **summary}, indent=2))


if __name__ == "__main__":
    main()
