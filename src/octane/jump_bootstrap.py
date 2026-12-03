"""Bounded low-jump imitation with ground-policy distillation and regression gates."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from octane.development import evaluate, inference, make_actor, schedule, write_json
from octane.interceptions import DRILL_PROFILES, JUMP_SHOT_STEPS, WINDOW_STEPS
from octane.interceptions import evaluate as evaluate_air
from octane.interceptions import schedule as air_schedule
from octane.native_env import NativeEnvPool, build_info
from octane.observations import ACTIONS
from octane.practice import models_for
from octane.practice_runtime import CONTRACT, load_models, save_recovery
from octane.shooting_suite import evaluate as evaluate_ground
from octane.shooting_suite import schedule as ground_schedule


def expert_action(step):
    controls = np.array([1, 0, 0, 0, 0, int(step < 4), 1, 0])
    return int(np.flatnonzero(np.all(ACTIONS == controls, axis=1))[0])


def demonstrations(
    seed,
    actor,
    episodes,
    teacher=None,
    profile="low_intercept_v1",
    ground_steps=512,
    mixed_ground=False,
    low_only=False,
):
    teacher = actor if teacher is None else teacher
    air_obs, labels, successes, goals = [], [], 0, 0
    pool = NativeEnvPool(1, seed, threads=1, start_profile=profile)
    pool.reset_all(2)
    neutral = int(np.flatnonzero(np.all(ACTIONS == 0, axis=1))[0])
    try:
        for _ in range(episodes):
            observations, actions = [], []
            hit = False
            scored = False
            team = int(pool.interception_teams[0])
            for step in range(JUMP_SHOT_STEPS if profile.startswith("jump_shot") else WINDOW_STEPS):
                action = expert_action(step)
                if not hit:
                    observations.append(pool.observations[team].copy())
                    actions.append(action)
                controls = np.full(2, neutral)
                controls[team] = action
                batch = pool.step_batch(controls, 2)
                hit = hit or bool(batch.airborne_contacts[team])
                scored = scored or bool(batch.goals[team])
                if batch.ended[0]:
                    break
            if hit:
                successes += 1
            if hit and scored:
                goals += 1
            if hit and (profile != "jump_shot_v1" or scored):
                air_obs.extend(observations)
                labels.extend(actions)
    finally:
        pool.close()
    if successes < 0.8 * episodes:
        raise RuntimeError("Expert demonstration feasibility below predeclared threshold")
    if profile == "jump_shot_v1" and goals < 0.5 * episodes:
        raise RuntimeError("Expert airborne-goal conversion below predeclared threshold")
    ground, targets = ground_examples(
        seed + 1, actor, teacher, steps=ground_steps, mixed=mixed_ground, low_only=low_only
    )
    return np.asarray(air_obs, np.float32), np.asarray(labels), ground, targets, successes, goals


def low_ball(observations):
    right_z = observations[:, 6] * observations[:, 4] - observations[:, 7] * observations[:, 3]
    ball_z = observations[:, 2] * 2044 + 2300 * (
        observations[:, 21] * observations[:, 5]
        + observations[:, 22] * right_z
        + observations[:, 23] * observations[:, 8]
    )
    return ball_z < 180


def ground_examples(seed, behavior, teacher, *, steps=512, mixed=False, low_only=False):
    pool = NativeEnvPool(
        16, seed, threads=2, start_profile="kickoff_v1" if mixed else "shooting_v1"
    )
    pool.reset_all(2)
    ground = []
    rng = np.random.default_rng(seed)
    modes = rng.choice(3, 16, p=[0.25, 0.5, 0.25])
    teams = rng.integers(2, size=16)
    try:
        for _ in range(steps):
            ground.append(pool.observations.copy())
            actions = inference(behavior, pool.observations, "cpu")
            if mixed:
                opponent_indexes = 2 * np.arange(16) + (1 - teams)
                scripts = opponent_indexes[modes == 1]
                sources = opponent_indexes[modes == 2]
                actions[scripts] = pool.teachers[scripts]
                if len(sources):
                    actions[sources] = inference(teacher, pool.observations[sources], "cpu")
            batch = pool.step_batch(actions, 2)
            if mixed and batch.ended.any():
                ended = np.flatnonzero(batch.ended)
                modes[ended] = rng.choice(3, len(ended), p=[0.25, 0.5, 0.25])
                teams[ended] = rng.integers(2, size=len(ended))
    finally:
        pool.close()
    ground = np.concatenate(ground)
    if low_only:
        ground = ground[low_ball(ground)]
    with torch.inference_mode():
        targets = torch.cat(
            [teacher(torch.as_tensor(chunk)).softmax(-1) for chunk in np.array_split(ground, 16)]
        )
    return ground, targets.clone()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument(
        "--selection", type=Path, default=Path("results/shooting-20261201/control/selection.json")
    )
    parser.add_argument(
        "--initialize",
        type=Path,
        help="Optional unpromoted jump checkpoint for a separate repair pilot",
    )
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--jump-row-only", action="store_true")
    parser.add_argument("--expert-rows-only", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--drill-profile", choices=DRILL_PROFILES, default="low_intercept_v1")
    parser.add_argument("--ground-ce-weight", type=float, default=0)
    parser.add_argument("--ground-logit-weight", type=float, default=0)
    parser.add_argument("--mixed-ground", action="store_true")
    parser.add_argument("--ground-low-only", action="store_true")
    parser.add_argument("--ground-steps", type=int, default=512)
    parser.add_argument("--air-weight", type=float)
    parser.add_argument("--ground-weight", type=float)
    parser.add_argument("--dagger-every", type=int, default=0)
    parser.add_argument("--ground-reference", type=Path)
    parser.add_argument("--seed", type=int, default=97101)
    parser.add_argument("--namespace", type=int, default=2026120800)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--episodes", type=int, default=384)
    parser.add_argument("--minutes", type=float, default=12)
    args = parser.parse_args()
    if args.jump_row_only and args.expert_rows_only:
        parser.error("Choose one classifier row mask")
    if (args.jump_row_only or args.expert_rows_only) and not args.freeze_backbone:
        parser.error("Jump-row-only needs --freeze-backbone")
    if args.repair and (not args.initialize or not args.ground_reference):
        parser.error("Repair requires --initialize and --ground-reference")
    if args.steps < 4 or args.episodes < 1 or args.minutes < 3:
        parser.error("Use positive demonstrations, at least four steps and three minutes")
    if args.output.exists() or args.results.exists():
        parser.error("Use new output paths")
    root, results = args.output.resolve(), args.results.resolve()
    root.mkdir(parents=True)
    results.mkdir(parents=True)
    source = json.loads(args.selection.read_text())
    checkpoint = Path(source["checkpoint"])
    assert (
        hashlib.sha256((checkpoint / "PPO_POLICY.pt").read_bytes()).hexdigest() == source["sha256"]
    )
    val = schedule(args.seed, args.namespace, 6)
    final = schedule(args.seed, args.namespace + 4, 12)
    for rows, namespace, count in [(val, args.namespace + 1, 6), (final, args.namespace + 5, 12)]:
        rows.extend(
            {**r, "opponent": "current_best"}
            for r in schedule(args.seed, namespace, count)
            if r["opponent"] == "old_shaped_101"
        )
    air_profile = args.drill_profile if args.drill_profile != "low_intercept_v1" else None
    val_air = air_schedule(args.seed, args.namespace + 2, 8, profile=air_profile)
    val_ground = ground_schedule(args.seed, args.namespace + 3, 12)
    final_air = air_schedule(args.seed, args.namespace + 6, 16, profile=air_profile)
    final_ground = ground_schedule(args.seed, args.namespace + 7, 24)
    air_weight, ground_weight = (0.1, 5.0) if args.repair else (0.5, 1.0)
    if args.air_weight is not None:
        air_weight = args.air_weight
    if args.ground_weight is not None:
        ground_weight = args.ground_weight
    plan = {
        "source": source,
        "seed": args.seed,
        "namespace": args.namespace,
        "steps": args.steps,
        "episodes": args.episodes,
        "workflow_minutes_cap": args.minutes,
        "device": "cpu",
        "method": (
            "legal open-loop jump/boost demonstrations to first successful touch; source "
            "soft-distribution KL on shooting self-play states"
        ),
        "loss": f"{air_weight} * air CE + {ground_weight} * ground KL(source || actor) + {args.ground_ce_weight} * ground greedy CE + {args.ground_logit_weight} * centered logit MSE",
        "repair": args.repair,
        "ground_ce_weight": args.ground_ce_weight,
        "ground_logit_weight": args.ground_logit_weight,
        "ground_distribution": "25% self-play/50% chaser/25% source on kickoff starts"
        if args.mixed_ground
        else "shooting self-play",
        "ground_steps": args.ground_steps,
        "ground_low_only": args.ground_low_only,
        "dagger_every_steps": args.dagger_every,
        "freeze_backbone": args.freeze_backbone,
        "jump_row_only": args.jump_row_only,
        "expert_rows_only": args.expert_rows_only,
        "initial_actor": str(args.initialize.resolve()) if args.initialize else str(checkpoint),
        "initial_actor_sha256": hashlib.sha256(
            ((args.initialize or checkpoint) / "PPO_POLICY.pt").read_bytes()
        ).hexdigest(),
        "ground_reference": str(args.ground_reference.resolve()) if args.ground_reference else None,
        "learning_rate": args.learning_rate,
        "drill_profile": args.drill_profile,
        "batch_each": 256,
        "checkpoints": sorted(set([0, args.steps // 4, args.steps // 2, args.steps])),
        "validation": val,
        "validation_seconds": 120,
        "validation_air": val_air,
        "validation_ground": val_ground,
        "final": final,
        "final_seconds": 180,
        "final_air": final_air,
        "final_ground": final_ground,
        "eligibility": (
            "jump_shot_v1 additionally requires >=25% goals after airborne contact; at least "
            "50% validation airborne contacts; shooting goals >= baseline-1; validation wins "
            ">= baseline-2/18; GD >= baseline-0.5; highest airborne count, then win rate and "
            "GD, earliest tie"
        ),
        "selection": (
            "freeze from validation only before any final assessments; no promotion from "
            "final outcomes"
        ),
        "no_ppo": True,
        "limits": (
            "narrow low interception teacher, no full aerial claim; one lineage; new final "
            "schedules"
        ),
    }
    plan["native_build"] = build_info()
    write_json(results / "plan.json", plan)
    shutil.copytree(
        Path(__file__).parent,
        root / "source_snapshot" / "octane",
        ignore=shutil.ignore_patterns("*.so", "__pycache__"),
    )
    shutil.copytree(Path("native"), root / "source_snapshot" / "native")
    shutil.copy("uv.lock", root / "source_snapshot" / "uv.lock")
    started = time.monotonic()
    deadline = started + args.minutes * 60
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    models = models_for("cpu")
    load_models(args.initialize or checkpoint, models)
    actor = models["actor"]
    teacher = make_actor("cpu")
    teacher.load_state_dict(
        torch.load(checkpoint / "PPO_POLICY.pt", map_location="cpu", weights_only=True)
    )
    teacher.eval()
    settings = {
        **CONTRACT,
        "learning_rate_start": 5e-5,
        "learning_rate_end": 5e-5,
        "entropy_start": 0.001,
        "entropy_end": 0.001,
        "decay_seconds": 1,
    }
    write_json(
        root / "metadata.json",
        {
            "config": settings,
            "source": source,
            "plan": plan,
            "imitation_only": True,
            "final_accessed": False,
        },
    )
    old = next(
        r["checkpoint"]
        for r in json.loads(Path("results/reward-study/frozen_selection.json").read_text())[
            "selected"
        ]
        if r["condition"] == "shaped" and r["training_seed"] == 101
    )
    opponent_paths = {"current_best": str(checkpoint)}

    def assess(path, entries, air, ground, seconds):
        matches = evaluate(
            path, old, entries, seconds, deadline=deadline, opponent_checkpoints=opponent_paths
        )
        if not matches["complete"] or time.monotonic() > deadline:
            raise TimeoutError("Jump bootstrap assessment budget")
        return {
            "matches": matches,
            "air": evaluate_air(path, air),
            "ground": evaluate_ground(path, ground),
        }

    baseline = assess(checkpoint, val, val_air, val_ground, 120)
    write_json(results / "validation-source.json", baseline)
    ao, labels, go, targets, successes, expert_goals = demonstrations(
        args.seed,
        actor,
        args.episodes,
        teacher,
        args.drill_profile,
        args.ground_steps,
        args.mixed_ground,
        args.ground_low_only,
    )
    if args.ground_reference:
        with np.load(args.ground_reference) as prior:
            go = np.concatenate([prior["ground_observations"], go])
            targets = torch.cat([torch.as_tensor(prior["ground_probabilities"]), targets])
        if args.ground_low_only:
            mask = low_ball(go)
            go, targets = go[mask], targets[mask]
    np.savez_compressed(
        root / "demonstrations.npz",
        air_observations=ao,
        labels=labels,
        ground_observations=go,
        ground_probabilities=targets.numpy(),
    )
    write_json(
        results / "demonstrations.json",
        {
            "data_sha256": hashlib.sha256((root / "demonstrations.npz").read_bytes()).hexdigest(),
            "data_path": str(root / "demonstrations.npz"),
            "expert_episodes": args.episodes,
            "successful_episodes": successes,
            "expert_airborne_goals": expert_goals,
            "air_samples": len(ao),
            "ground_samples": len(go),
            "ground_teacher_sha256": source["sha256"],
            "historical_evaluation_opponent_in_training": False,
        },
    )
    ao, labels, go = torch.as_tensor(ao), torch.as_tensor(labels), torch.as_tensor(go)
    if args.freeze_backbone:
        for parameter in actor.parameters():
            parameter.requires_grad_(False)
        for parameter in actor.model[6].parameters():
            parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(
        [p for p in actor.parameters() if p.requires_grad], lr=args.learning_rate, eps=1e-5
    )
    models["actor_optimizer"] = optimizer
    best = checkpoint
    best_score = (-1, -1, -1)
    best_step = 0
    history = []
    for step in range(1, args.steps + 1):
        if time.monotonic() > deadline - 90:
            raise TimeoutError("Jump bootstrap training budget")
        if args.dagger_every and step > 1 and (step - 1) % args.dagger_every == 0:
            fresh, probabilities = ground_examples(
                args.seed + step,
                actor,
                teacher,
                steps=args.ground_steps,
                mixed=args.mixed_ground,
                low_only=args.ground_low_only,
            )
            go = torch.cat([go, torch.as_tensor(fresh)])
            targets = torch.cat([targets, probabilities])
            data_path = root / f"dagger-{step}.npz"
            np.savez_compressed(data_path, observations=fresh, probabilities=probabilities.numpy())
            write_json(
                results / f"dagger-{step}.json",
                {
                    "samples": len(fresh),
                    "total_ground_samples": len(go),
                    "data_path": str(data_path),
                    "sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
                },
            )
        ia = rng.integers(len(ao), size=256)
        ig = rng.integers(len(go), size=256)
        air_loss = F.cross_entropy(actor(ao[ia]), labels[ia])
        ground_logits = actor(go[ig])
        ground_kl = F.kl_div(ground_logits.log_softmax(-1), targets[ig], reduction="batchmean")
        ground_ce = F.cross_entropy(ground_logits, targets[ig].argmax(-1))
        source_log = targets[ig].clamp_min(torch.finfo(torch.float32).tiny).log()
        ground_logit_mse = F.mse_loss(
            ground_logits - ground_logits.mean(-1, keepdim=True),
            source_log - source_log.mean(-1, keepdim=True),
        )
        loss = (
            air_weight * air_loss
            + ground_weight * ground_kl
            + args.ground_ce_weight * ground_ce
            + args.ground_logit_weight * ground_logit_mse
        )
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite distillation loss")
        optimizer.zero_grad()
        loss.backward()
        if args.jump_row_only or args.expert_rows_only:
            head = actor.model[6]
            mask = torch.zeros(90, dtype=torch.float32)
            mask[expert_action(0)] = 1
            if args.expert_rows_only:
                mask[expert_action(5)] = 1
            head.weight.grad.mul_(mask[:, None])
            head.bias.grad.mul_(mask)
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
        optimizer.step()
        if step in plan["checkpoints"]:
            path = save_recovery(
                root,
                f"{step}-imitation",
                models,
                {
                    "stage": 2,
                    "transitions": 0,
                    "training_seconds": 0,
                    "imitation_steps": step,
                    "imitation_learning_rate": args.learning_rate,
                    "entropy_coefficient": 0.001,
                },
                settings,
                rng,
            )
            value = assess(path, val, val_air, val_ground, 120)
            write_json(results / f"validation-{step}.json", value)
            m, b = value["matches"]["summary"], baseline["matches"]["summary"]
            air = value["air"]["summary"]
            eligible = (
                (
                    args.drill_profile != "jump_shot_v1"
                    or air["goals_after_airborne_contact"] >= 0.25 * air["trials"]
                )
                and air["airborne_success_rate"] >= 0.5
                and value["ground"]["summary"]["goals"]
                >= baseline["ground"]["summary"]["goals"] - 1
                and m["wins"] >= b["wins"] - 2
                and m["average_goal_difference"] >= b["average_goal_difference"] - 0.5
            )
            score = (air["airborne_contacts"], m["win_rate"], m["average_goal_difference"])
            if eligible and score > best_score:
                best, best_score, best_step = path, score, step
            row = {
                "step": step,
                "air_ce": float(air_loss.detach()),
                "ground_kl": float(ground_kl.detach()),
                "ground_ce": float(ground_ce.detach()),
                "ground_logit_mse": float(ground_logit_mse.detach()),
                "eligible": eligible,
                "air": air,
                "ground": value["ground"]["summary"],
                "matches": m,
            }
            history.append(row)
            print("VALIDATION " + json.dumps(row), flush=True)
    selection = {
        "checkpoint": str(best),
        "sha256": hashlib.sha256((best / "PPO_POLICY.pt").read_bytes()).hexdigest(),
        "frozen_before_final": True,
        "imitation_steps": best_step,
        "source": source,
        "rule": plan["eligibility"],
    }
    write_json(results / "selection.json", selection)
    metadata = json.loads((root / "metadata.json").read_text())
    metadata["final_accessed"] = True
    metadata["final_accessed_by"] = "jump_bootstrap"
    write_json(root / "metadata.json", metadata)
    final_results = {}
    for name, path in [("source", checkpoint), ("selected", best)]:
        value = assess(path, final, final_air, final_ground, 180)
        write_json(results / f"final-{name}.json", value)
        final_results[name] = {key: v["summary"] for key, v in value.items()}
    summary = {
        "status": "complete",
        "workflow_seconds": time.monotonic() - started,
        "selection": selection,
        "selected_is_source": best_step == 0,
        "validation": history,
        "final": final_results,
        "overnight_started": False,
        "note": (
            "Imitation bootstrap only; no PPO, one lineage, narrow drill skill, final "
            "assessments consumed"
        ),
    }
    write_json(results / "summary.json", summary)
    write_json(root / "summary.json", summary)
    print("COMPLETE " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
