"""Bounded continuation practice: recovery, full-loop timing and paired evaluation."""

import argparse
import csv
import hashlib
import json
import random
import shutil
import signal
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from rlgym_ppo.ppo import ValueEstimator

from octane.development import (
    evaluate,
    make_actor,
    make_pool,
    schedule,
    selection_score,
    write_json,
)
from octane.league import SnapshotLeague, anchor_manifest
from octane.native_env import build_info
from octane.practice_runtime import (
    CONTRACT,
    Rollout,
    atomic_json,
    initial_rates,
    load_models,
    random_state,
    restore_random_state,
    save_recovery,
    verified_recovery,
)
from octane.retention import prune_recoveries
from octane.shooting import REWARD_PROFILES, START_PROFILES, component_names


def models_for(device):
    actor = make_actor(device)
    critic = ValueEstimator(103, [512, 512, 256], device).to(device)
    return {
        "actor": actor,
        "critic": critic,
        "frozen": make_actor(device),
        "actor_optimizer": torch.optim.Adam(actor.parameters(), lr=5e-5, eps=1e-5),
        "critic_optimizer": torch.optim.Adam(critic.parameters(), lr=5e-5, eps=1e-5),
    }


def load_rehearsal(models, settings, device):
    path = settings.get("rehearsal_data")
    if not path:
        return
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != settings["rehearsal_sha256"]:
        raise ValueError("Rehearsal dataset checksum mismatch")
    with np.load(path) as data:
        obs, probabilities = data["observations"], data["probabilities"]
    if (
        obs.ndim != 2
        or obs.shape[1] != 103
        or probabilities.shape != (len(obs), 90)
        or not len(obs)
        or not np.isfinite(obs).all()
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.allclose(probabilities.sum(-1), 1, atol=1e-5)
    ):
        raise ValueError("Invalid rehearsal data contract")
    models["rehearsal"] = (
        torch.as_tensor(obs, device=device),
        torch.as_tensor(probabilities, device=device),
    )


def evaluate_preserving_rng(checkpoint, old, entries, seconds, rng, **kwargs):
    state = random_state(rng)
    try:
        return evaluate(checkpoint, old, entries, seconds, **kwargs)
    finally:
        restore_random_state(state, rng)


def complete_selection(result, entries, ground_floor=None):
    actual = [(r["opponent"], r["match"], r["seed"], r["policy_team"]) for r in result["matches"]]
    expected = [(r["opponent"], r["match"], r["seed"], r["policy_team"]) for r in entries]
    if not result.get("complete", False) or actual != expected:
        raise ValueError("Incomplete or mismatched validation cannot select a checkpoint")
    scenes = result.get("jump_validation")
    varied = scenes.get("varied_air") if scenes else None
    if ground_floor is not None:
        required = ("air", "ground", "varied_air") if varied else ("air", "ground")
        if not scenes or not all(scenes[k].get("complete") for k in required):
            raise ValueError("Incomplete jump/ground validation cannot select a checkpoint")
        air, ground = scenes["air"]["summary"], scenes["ground"]["summary"]
        if (
            air["airborne_success_rate"] < 0.5
            or air["goals_after_airborne_contact"] < 0.25 * air["trials"]
            or ground["goals"] < ground_floor - 1
            or (varied and varied["summary"]["airborne_success_rate"] < 0.25)
        ):
            return (-float("inf"),) * (4 if varied else 3)
    score = selection_score(result)
    if varied:
        return (score[0], varied["summary"]["airborne_contacts"], score[1], score[2])
    return score


def benchmark_loop(args, source, settings, deadline):
    """Benchmark the practice loop with disposable copies of the source models."""
    rows = []
    candidates = (
        [(args.workers, args.sim_threads)] if args.workers else [(32, 4), (32, 8), (64, 4), (64, 8)]
    )
    for workers, threads in candidates:
        for repeat in range(args.benchmark_repeats):
            if time.monotonic() >= deadline:
                break
            torch.manual_seed(args.seed)
            models = models_for(args.device)
            load_models(source, models)
            load_rehearsal(models, settings, args.device)
            if settings.get("league_manifest"):
                models["league"] = SnapshotLeague(args.device, settings["league_rolling_limit"])
                models["league"].load_anchors(settings["league_manifest"])
            pool = make_pool(
                workers,
                args.seed,
                args.collector,
                threads,
                settings.get("reward_profile", "development_v1"),
                settings.get("start_profile", "development_v1"),
                settings.get("drill_fraction", 0.1),
            )
            pool.reset_all(settings["initial_stage"])
            rng = np.random.default_rng(args.seed)
            modes = rng.choice(
                3,
                workers,
                p=(
                    settings.get("opponent_probabilities")
                    or ([0.15, 0.75, 0.10] if settings["initial_stage"] == 0 else [0.4, 0.4, 0.2])
                ),
            )
            teams = rng.integers(2, size=workers)
            drill = np.flatnonzero(pool.interception_workers)
            modes[drill] = 1
            teams[drill] = pool.interception_teams[drill]
            opponent_ids = None
            if "league" in models:
                opponent_ids = np.full(workers, -1, dtype=int)
                opponent_ids[modes == 2] = models["league"].sample(rng, int((modes == 2).sum()))
            buffer = Rollout(max(16, args.rollout // (2 * workers)), workers)
            try:
                for i in range(3):
                    begin = time.monotonic()
                    timing = buffer.collect(
                        pool,
                        models["actor"],
                        models.get("league", models["frozen"]),
                        args.device,
                        rng,
                        settings["initial_stage"],
                        modes,
                        teams,
                        opponent_ids=opponent_ids,
                        probabilities=settings.get("opponent_probabilities"),
                    )
                    report = buffer.update(timing["steps"], models, args.device, rng, 0.0, settings)
                    elapsed = time.monotonic() - begin
                    if i:
                        row = {
                            "workers": workers,
                            "sim_threads": threads,
                            "collector": args.collector,
                            "device": args.device,
                            "repeat": repeat,
                            "sample": i,
                            "elapsed_seconds": elapsed,
                            **{
                                k: v
                                for k, v in timing.items()
                                if k not in ("components", "shot_diagnostics")
                            },
                            "critic_seconds": report["critic_seconds"],
                            "ppo_seconds": report["ppo_seconds"],
                            "optimizer_steps": report["optimizer_steps"],
                            "joint_sps": timing["joint_transitions"] / elapsed,
                            "learner_sps": timing["learner_transitions"] / elapsed,
                        }
                        rows.append(row)
                        print("FULL_BENCHMARK " + json.dumps(row), flush=True)
            finally:
                pool.close()
    if not rows:
        raise RuntimeError("No full-loop benchmark completed")
    medians = {
        (w, t): np.median(
            [r["learner_sps"] for r in rows if (r["workers"], r["sim_threads"]) == (w, t)]
        )
        for w, t in {(r["workers"], r["sim_threads"]) for r in rows}
    }
    best = max(medians, key=medians.get)
    return best, rows


def run(args):
    torch.set_num_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; check host visibility")
    source = (args.resume or args.initialize).resolve()
    source_metadata = json.loads((source.parent.parent / "metadata.json").read_text())
    parent_progress = json.loads((source / "progress.json").read_text())
    resumed = verified_recovery(source) if args.resume else None
    baseline_record = None
    if args.baseline_selection:
        baseline_record = json.loads(args.baseline_selection.read_text())
        baseline_path = Path(baseline_record["checkpoint"]).resolve()
        if (
            hashlib.sha256((baseline_path / "PPO_POLICY.pt").read_bytes()).hexdigest()
            != baseline_record["sha256"]
        ):
            raise ValueError("Selection baseline checksum mismatch")
    else:
        baseline_path = source
    settings = (
        resumed["settings"]
        if resumed
        else {
            "contract": CONTRACT,
            "seed": args.seed,
            "collector": args.collector,
            "rollout": args.rollout,
            "initial_stage": parent_progress.get("stage", 2),
            **initial_rates(source_metadata["config"], parent_progress),
            "learning_rate_end": 5e-5,
            "entropy_end": 0.001,
            "decay_seconds": args.train_minutes * 60,
            "validation_namespace": args.namespace,
            "validation_matches": args.validation_matches,
            "validation_seconds": args.validation_seconds,
            "final_namespace": args.namespace + 1,
            "final_matches": args.final_matches,
            "final_seconds": args.final_seconds,
            "opponents": (
                "40% current self-play, 15% script, 45% frozen league"
                if args.league
                else "unchanged script/current self-play/single frozen snapshot mixture"
            ),
            "teacher_enabled": False,
            "gamma": 0.995,
            "gae_lambda": 0.95,
            "reward_profile": args.reward_profile,
            "start_profile": args.start_profile,
            "drill_fraction": args.drill_fraction,
            "reward_components": component_names(args.reward_profile),
            "reward_definition": "versioned development reward; see reward_profile and source snapshot",
            "max_transitions": args.max_transitions,
            "evaluate_every_transitions": args.evaluate_every_transitions,
            "snapshot_every_transitions": args.snapshot_every_transitions,
            "league_manifest": anchor_manifest(
                args.league_anchors,
                source=source,
                extra_sources=[baseline_path] if args.baseline_selection else [],
            )
            if args.league
            else [],
            "league_rolling_limit": args.league_rolling_limit if args.league else 0,
            "opponent_probabilities": [0.4, 0.15, 0.45] if args.league else None,
            "strong_validation": args.strong_validation,
            "jump_validation": args.jump_validation,
            "regression_baseline": str(baseline_path) if args.strong_validation else None,
            "selection_baseline": str(baseline_path) if args.baseline_selection else None,
            "selection_baseline_manifest": baseline_record,
            "rehearsal_data": str(args.rehearsal_data.resolve()) if args.rehearsal_data else None,
            "rehearsal_sha256": hashlib.sha256(args.rehearsal_data.read_bytes()).hexdigest()
            if args.rehearsal_data
            else None,
            "rehearsal_coefficient": args.rehearsal_coefficient,
        }
    )
    if resumed:
        if args.baseline_selection and settings.get("selection_baseline") != str(baseline_path):
            raise ValueError("Resume selection baseline differs")
        if bool(settings.get("league_manifest")) != bool(args.league):
            raise ValueError("Resume league mode differs")
        if source_metadata.get("final_accessed"):
            raise ValueError(
                "This experiment's final schedule was accessed; initialize with a fresh namespace"
            )
        for key, value in {
            "seed": args.seed,
            "collector": args.collector,
            "rollout": args.rollout,
            "validation_namespace": args.namespace,
            "validation_matches": args.validation_matches,
            "validation_seconds": args.validation_seconds,
            "final_matches": args.final_matches,
            "final_seconds": args.final_seconds,
            "reward_profile": args.reward_profile,
            "start_profile": args.start_profile,
            "drill_fraction": args.drill_fraction,
            "max_transitions": args.max_transitions,
            "evaluate_every_transitions": args.evaluate_every_transitions,
            "snapshot_every_transitions": args.snapshot_every_transitions,
            "strong_validation": args.strong_validation,
            "jump_validation": args.jump_validation,
            "rehearsal_data": str(args.rehearsal_data.resolve()) if args.rehearsal_data else None,
            "rehearsal_coefficient": args.rehearsal_coefficient,
        }.items():
            default = {
                "reward_profile": "development_v1",
                "start_profile": "development_v1",
                "drill_fraction": 0.1,
                "max_transitions": 0,
                "evaluate_every_transitions": 0,
                "snapshot_every_transitions": 0,
                "strong_validation": False,
                "jump_validation": False,
                "rehearsal_coefficient": 0.0,
            }.get(key)
            if settings.get(key, default) != value:
                raise ValueError(f"Resume {key} differs; use original settings or --initialize")
    root, results = args.output.resolve(), args.results.resolve()
    root.mkdir(parents=True, exist_ok=False)
    results.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + args.minutes * 60
    training_cutoff = deadline - args.reserve_minutes * 60
    validation = schedule(args.seed, args.namespace, args.validation_matches)
    final_schedule = schedule(args.seed, args.namespace + 1, args.final_matches)
    opponent_paths = {}
    if settings.get("strong_validation"):
        opponent_paths["current_best"] = settings["regression_baseline"]
        for target, namespace, matches in [
            (validation, args.namespace + 2, args.validation_matches),
            (final_schedule, args.namespace + 3, args.final_matches),
        ]:
            for row in schedule(args.seed, namespace, matches):
                if row["opponent"] == "old_shaped_101":
                    target.append({**row, "opponent": "current_best"})
    scene_schedules = {}
    if settings.get("jump_validation"):
        from octane.interceptions import schedule as air_schedule
        from octane.shooting_suite import schedule as ground_schedule

        for phase, air_offset, ground_offset, pairs in [
            ("validation", 4, 5, 8),
            ("final", 6, 7, 16),
        ]:
            scene_schedules[phase] = {
                "air": air_schedule(
                    args.seed, args.namespace + air_offset, pairs, profile="jump_shot_v1"
                ),
                "ground": ground_schedule(
                    args.seed, args.namespace + ground_offset, 12 if phase == "validation" else 24
                ),
            }
        if settings.get("start_profile") == "jump_shot_varied_v1":
            for phase, offset, pairs in [("validation", 8, 8), ("final", 9, 16)]:
                scene_schedules[phase]["varied_air"] = air_schedule(
                    args.seed, args.namespace + offset, pairs, profile="jump_shot_varied_v1"
                )
    historical = json.loads(Path("results/reward-study/frozen_selection.json").read_text())
    old = next(
        r
        for r in historical["selected"]
        if r["condition"] == "shaped" and r["training_seed"] == 101
    )
    if (
        hashlib.sha256((Path(old["checkpoint"]) / "PPO_POLICY.pt").read_bytes()).hexdigest()
        != old["sha256"]
    ):
        raise ValueError("Historical evaluation policy changed")
    source_hash = hashlib.sha256((source / "PPO_POLICY.pt").read_bytes()).hexdigest()
    metadata = {
        "config": {**CONTRACT, **settings},
        "source_checkpoint": str(source),
        "source_sha256": source_hash,
        "mode": "resume" if resumed else "initialize",
        "source_config": source_metadata["config"],
        "budget": {
            "workflow_minutes": args.minutes,
            "active_training_minutes": args.train_minutes,
            "minimum_final_reserve_minutes": args.reserve_minutes,
            "validation_every_active_seconds": args.evaluate_every_seconds,
            "recovery_every_seconds": args.checkpoint_seconds,
            "max_joint_transitions": args.max_transitions,
            "validation_every_joint_transitions": args.evaluate_every_transitions,
            "defer_final": args.defer_final,
        },
        "validation": validation,
        "final_schedule": final_schedule,
        "old_checkpoint": old,
        "opponent_checkpoints": opponent_paths,
        "scene_schedules": scene_schedules,
        "regression_opponent_note": (
            "current_best is also a training anchor in league mode; not an unseen-opponent test"
        ),
        "final_accessed": False,
        "retention_managed": True,
        "retention": {
            "keep_recent": args.keep_recent_recoveries,
            "keep_every": args.keep_every_recoveries,
        },
        "practice_only": True,
        "selection_rule": (
            "complete validation win rate, varied airborne contacts, goal difference, contacts/minute; earlier tie; candidate jump/ground gates"
            if args.jump_validation and args.start_profile == "jump_shot_varied_v1"
            else "complete validation win rate, goal difference, contacts/minute; earlier tie"
        ),
        "resume_limit": (
            "episodes restart; simulator/internal respawn RNG and in-flight rollouts not restored"
        ),
        "imitation": (
            "skipped; initialize trained actor/critic with fresh optimizers, or resume full "
            "optimizer state"
        ),
    }
    if args.collector == "native":
        metadata["native_build"] = build_info()
    write_json(root / "metadata.json", metadata)
    write_json(results / "protocol.json", metadata)
    snapshot = root / "source_snapshot"
    shutil.copytree(
        Path(__file__).parent,
        snapshot / "octane",
        ignore=shutil.ignore_patterns("__pycache__", "*.so"),
    )
    shutil.copytree(Path(__file__).resolve().parents[2] / "native", snapshot / "native")
    shutil.copy("uv.lock", snapshot / "uv.lock")
    # Benchmark weights/optimizers are isolated from the eventual training state.
    if resumed:
        workers, threads = resumed["progress"]["workers"], resumed["progress"]["sim_threads"]
        rows = []
    else:
        (workers, threads), rows = benchmark_loop(
            args, source, settings, min(training_cutoff, started + 120)
        )
    write_json(root / "benchmark.json", rows)
    metadata["config"].update({"workers": workers, "sim_threads": threads, "device": args.device})
    write_json(root / "metadata.json", metadata)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    models = models_for(args.device)
    if settings.get("league_manifest"):
        models["league"] = SnapshotLeague(args.device, settings["league_rolling_limit"])
        if not resumed:
            models["league"].load_anchors(settings["league_manifest"])
    restored = load_models(source, models, resume=bool(resumed), expected_settings=settings)
    load_rehearsal(models, settings, args.device)
    pool = make_pool(
        workers,
        args.seed,
        args.collector,
        threads,
        settings.get("reward_profile", "development_v1"),
        settings.get("start_profile", "development_v1"),
        settings.get("drill_fraction", 0.1),
    )
    pool.reset_all(settings["initial_stage"])
    progress = (
        dict(restored["progress"])
        if restored
        else {
            "transitions": 0,
            "learner_transitions": 0,
            "total_optimizer_steps": 0,
            "training_seconds": 0.0,
            "stage": settings["initial_stage"],
            "recent_contacts": [],
            "recent_goals": [],
            "last_snapshot_seconds": 0.0,
            "workers": workers,
            "sim_threads": threads,
            "parent_transitions": parent_progress.get("transitions", 0),
        }
    )
    if restored:
        if restored["reset_rng"] is not None:
            pool.restore_reset_rng_states(restored["reset_rng"], progress["stage"])
        restore_random_state(restored["random"], rng)
    modes = rng.choice(
        3,
        workers,
        p=(
            settings.get("opponent_probabilities")
            or ([0.15, 0.75, 0.10] if progress["stage"] == 0 else [0.4, 0.4, 0.2])
        ),
    )
    teams = rng.integers(2, size=workers)
    drill = np.flatnonzero(pool.interception_workers)
    modes[drill] = 1
    teams[drill] = pool.interception_teams[drill]
    opponent_ids = None
    if "league" in models:
        opponent_ids = np.full(workers, -1, dtype=int)
        opponent_ids[modes == 2] = models["league"].sample(rng, int((modes == 2).sum()))
    # Restarted episodes get newly sampled opponents; this is recorded resume behavior.
    stop = {"requested": False}
    handlers = {}

    def request_stop(signum, frame):
        stop["requested"] = True
        print(f"STOP_REQUESTED signal={signum}; saving at the next safe boundary", flush=True)

    for sig in (signal.SIGINT, signal.SIGTERM):
        handlers[sig] = signal.signal(sig, request_stop)
    buffer = Rollout(max(16, args.rollout // (2 * workers)), workers)
    checkpoint_index = 0
    latest = None

    def checkpoint(label):
        nonlocal checkpoint_index, latest
        checkpoint_index += 1
        if label == "recovery":
            progress["recovery_sequence"] = progress.get("recovery_sequence", 0) + 1
        latest = save_recovery(
            root,
            f"{progress['transitions']}-{label}-{checkpoint_index}",
            models,
            dict(progress),
            settings,
            rng,
            pool,
        )
        if label == "recovery" and args.keep_recent_recoveries:
            prune_recoveries(
                root,
                args.keep_recent_recoveries,
                args.keep_every_recoveries,
                [progress.get("baseline_checkpoint"), progress.get("best_checkpoint"), latest],
            )
        return latest

    def assess(path, entries, seconds, **kwargs):
        state = random_state(rng)
        try:
            result = evaluate_preserving_rng(
                path,
                old["checkpoint"],
                entries,
                seconds,
                rng,
                deadline=deadline,
                should_stop=lambda: stop["requested"],
                shot_metrics=True,
                opponent_checkpoints=opponent_paths,
                **kwargs,
            )
            if settings.get("jump_validation") and result["complete"] and not stop["requested"]:
                from octane.interceptions import evaluate as air_evaluate
                from octane.shooting_suite import evaluate as ground_evaluate

                phase = "final" if entries is final_schedule else "validation"
                scenes = scene_schedules[phase]
                result["jump_validation"] = {
                    "air": air_evaluate(path, scenes["air"]),
                    "ground": ground_evaluate(path, scenes["ground"]),
                }
                if "varied_air" in scenes:
                    result["jump_validation"]["varied_air"] = air_evaluate(
                        path, scenes["varied_air"]
                    )
            return result
        finally:
            restore_random_state(state, rng)

    best = best_score = None
    status = "training"
    try:
        starting_checkpoint = checkpoint("baseline")
        baseline = Path(
            progress.get("baseline_checkpoint")
            or settings.get("selection_baseline")
            or starting_checkpoint
        )
        progress["baseline_checkpoint"] = str(baseline)
        baseline_eval = assess(baseline, validation, args.validation_seconds)
        write_json(root / "validation-baseline.json", baseline_eval)
        ground_floor = (
            baseline_eval["jump_validation"]["ground"]["summary"]["goals"]
            if settings.get("jump_validation")
            else None
        )
        best, best_score = baseline, complete_selection(baseline_eval, validation)
        if restored and progress.get("best_checkpoint"):
            prior = assess(Path(progress["best_checkpoint"]), validation, args.validation_seconds)
            write_json(root / "validation-prior-best.json", prior)
            if (
                prior["complete"]
                and complete_selection(prior, validation, ground_floor) > best_score
            ):
                best, best_score = (
                    Path(progress["best_checkpoint"]),
                    complete_selection(prior, validation, ground_floor),
                )
        progress["best_checkpoint"] = str(best)
        next_validation = progress["training_seconds"] + args.evaluate_every_seconds
        next_validation_steps = progress["transitions"] + args.evaluate_every_transitions
        next_checkpoint = time.monotonic() + args.checkpoint_seconds
        with (root / "metrics.csv").open("w", newline="") as stream:
            writer = None
            while (
                progress["training_seconds"] < args.train_minutes * 60
                and time.monotonic() < training_cutoff
                and not stop["requested"]
                and (not args.max_transitions or progress["transitions"] < args.max_transitions)
            ):
                begin = time.monotonic()
                info = buffer.collect(
                    pool,
                    models["actor"],
                    models.get("league", models["frozen"]),
                    args.device,
                    rng,
                    progress["stage"],
                    modes,
                    teams,
                    lambda: stop["requested"] or time.monotonic() >= training_cutoff,
                    opponent_ids=opponent_ids,
                    probabilities=settings.get("opponent_probabilities"),
                )
                fraction = min(
                    1.0,
                    progress["transitions"] / args.max_transitions
                    if args.max_transitions
                    else progress["training_seconds"] / settings["decay_seconds"],
                )
                report = buffer.update(info["steps"], models, args.device, rng, fraction, settings)
                cycle = time.monotonic() - begin
                progress["learning_rate"] = report["learning_rate"]
                progress["entropy_coefficient"] = report["entropy_coefficient"]
                progress["training_seconds"] += cycle
                progress["transitions"] += info["joint_transitions"]
                progress["learner_transitions"] += info["learner_transitions"]
                progress["total_optimizer_steps"] += report["optimizer_steps"]
                exposure = info["learner_transitions"] / 900
                contacts, goals = info["contacts"] / exposure, info["goals"] / exposure
                for key, value in (("recent_contacts", contacts), ("recent_goals", goals)):
                    progress[key] = (progress[key] + [value])[-5:]
                if (
                    progress["stage"] == 0
                    and len(progress["recent_contacts"]) >= 3
                    and np.mean(progress["recent_contacts"][-3:]) >= 8
                ):
                    progress["stage"] = 1
                elif (
                    progress["stage"] == 1
                    and len(progress["recent_goals"]) >= 5
                    and np.mean(progress["recent_goals"]) >= 0.5
                    and np.mean(progress["recent_contacts"]) >= 8
                    and progress["transitions"] + progress["parent_transitions"] >= 1_000_000
                ):
                    progress["stage"] = 2
                row = {
                    "elapsed_seconds": time.monotonic() - started,
                    **{
                        k: progress[k]
                        for k in (
                            "transitions",
                            "learner_transitions",
                            "training_seconds",
                            "stage",
                            "total_optimizer_steps",
                        )
                    },
                    "collection_sps": info["joint_transitions"] / info["collection_seconds"],
                    "overall_sps": info["joint_transitions"] / cycle,
                    "learner_sps": info["learner_transitions"] / cycle,
                    "contacts_per_minute": contacts,
                    "goals_per_minute": goals,
                    "airborne_contacts_per_minute": info["airborne_contacts"] / exposure,
                    "interception_learner_transitions": info["interception_learner_transitions"],
                    "league_size": len(models["league"].records) if "league" in models else 0,
                    "on_target_touch_fraction": float(
                        info["shot_diagnostics"][0] / max(info["contacts"], 1)
                    ),
                    "own_target_touch_fraction": float(
                        info["shot_diagnostics"][1] / max(info["contacts"], 1)
                    ),
                    "mean_contact_quality_gain": float(
                        info["shot_diagnostics"][2] / max(info["contacts"], 1)
                    ),
                    "mean_on_target_speed": float(
                        info["shot_diagnostics"][3] / max(info["shot_diagnostics"][0], 1)
                    ),
                    "wide_touch_fraction": float(
                        info["shot_diagnostics"][4] / max(info["contacts"], 1)
                    ),
                    **{
                        k: info[k]
                        for k in ("inference_seconds", "environment_seconds", "collection_seconds")
                    },
                    **report,
                    **{
                        f"reward_{n}_per_minute": float(v / exposure)
                        for n, v in zip(
                            component_names(settings.get("reward_profile", "development_v1")),
                            info["components"],
                            strict=True,
                        )
                    },
                }
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                if (
                    progress["transitions"] // 1_000_000
                    != (progress["transitions"] - info["joint_transitions"]) // 1_000_000
                ):
                    print("TRAIN " + json.dumps(row), flush=True)
                snapshot_due = (
                    progress["transitions"] - progress.get("last_snapshot_transitions", 0)
                    >= args.snapshot_every_transitions
                    if args.snapshot_every_transitions
                    else progress["training_seconds"] - progress["last_snapshot_seconds"] >= 300
                )
                if snapshot_due:
                    if "league" in models:
                        models["league"].add(
                            models["actor"].state_dict(), {"transitions": progress["transitions"]}
                        )
                    models["frozen"].load_state_dict(models["actor"].state_dict())
                    progress["last_snapshot_seconds"] = progress["training_seconds"]
                    progress["last_snapshot_transitions"] = progress["transitions"]
                if "league" in models:
                    models["league"].prune(opponent_ids[modes == 2])
                if time.monotonic() >= next_checkpoint:
                    checkpoint("recovery")
                    next_checkpoint = time.monotonic() + args.checkpoint_seconds
                validation_due = (
                    progress["transitions"] >= next_validation_steps
                    if args.evaluate_every_transitions
                    else progress["training_seconds"] >= next_validation
                )
                if validation_due and not stop["requested"]:
                    candidate = checkpoint("validation")
                    result = assess(candidate, validation, args.validation_seconds)
                    write_json(root / f"validation-{progress['transitions']}.json", result)
                    if result["complete"]:
                        score = complete_selection(result, validation, ground_floor)
                        if score > best_score:
                            best, best_score = candidate, score
                            progress["best_checkpoint"] = str(best)
                    print("VALIDATION " + json.dumps(result["summary"]), flush=True)
                    next_validation = progress["training_seconds"] + args.evaluate_every_seconds
                    next_validation_steps = (
                        progress["transitions"] + args.evaluate_every_transitions
                    )
            final_checkpoint = checkpoint("latest")
        status = "interrupted" if stop["requested"] else "trained"
        if not stop["requested"]:
            result = assess(final_checkpoint, validation, args.validation_seconds)
            write_json(root / f"validation-{progress['transitions']}.json", result)
            if (
                result["complete"]
                and complete_selection(result, validation, ground_floor) > best_score
            ):
                best, best_score = (
                    final_checkpoint,
                    complete_selection(result, validation, ground_floor),
                )
            selection = {
                "checkpoint": str(best.resolve()),
                "sha256": hashlib.sha256((best / "PPO_POLICY.pt").read_bytes()).hexdigest(),
                "validation_score": best_score,
                "rule": metadata["selection_rule"],
                "config": metadata["config"],
                "frozen_before_final": True,
                "baseline_checkpoint": str(baseline),
            }
            write_json(root / "selection.json", selection)
            if args.defer_final:
                summary = {
                    "status": "selection_frozen",
                    "elapsed_seconds": time.monotonic() - started,
                    "progress": progress,
                    "selected_checkpoint": str(best),
                    "latest_checkpoint": str(latest),
                    "transition_target_met": not args.max_transitions
                    or progress["transitions"] >= args.max_transitions,
                }
                write_json(root / "summary.json", summary)
                print("SELECTION_FROZEN " + json.dumps(summary), flush=True)
                return
            metadata["final_accessed"] = True
            write_json(root / "metadata.json", metadata)
            selected_final = assess(
                best, final_schedule, args.final_seconds, destination=root / "replays", record=True
            )
            write_json(root / "final_evaluation.json", selected_final)
            baseline_final = assess(baseline, final_schedule, args.final_seconds)
            write_json(root / "baseline_final_evaluation.json", baseline_final)
            status = (
                "complete"
                if selected_final["complete"] and baseline_final["complete"]
                else "time_limited"
            )
        summary = {
            "status": status,
            "elapsed_seconds": time.monotonic() - started,
            "progress": progress,
            "selected_checkpoint": str(best) if best else None,
            "latest_checkpoint": str(latest),
            "final": selected_final["summary"] if not stop["requested"] else None,
            "baseline_final": baseline_final["summary"] if not stop["requested"] else None,
        }
        write_json(root / "summary.json", summary)
    except BaseException:
        atomic_json(
            root / "failure.json",
            {"traceback": traceback.format_exc(), "latest_checkpoint": str(latest)},
        )
        raise
    finally:
        pool.close()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        # Small artifacts survive interruption/failure; checkpoints remain in ignored runs/.
        for path in root.glob("*.json"):
            shutil.copy(path, results / path.name)
        if (root / "metrics.csv").exists():
            shutil.copy(root / "metrics.csv", results / "metrics.csv")
        if (root / "replays").exists():
            shutil.copytree(root / "replays", results / "replays", dirs_exist_ok=True)
    print("COMPLETE " + json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--initialize", type=Path)
    source.add_argument("--resume", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument(
        "--baseline-selection",
        type=Path,
        help="Keep a proven selection eligible when initializing an experimental actor",
    )
    parser.add_argument(
        "--minutes", type=float, default=40, help="Workflow cap including evaluation"
    )
    parser.add_argument(
        "--train-minutes", type=float, default=20, help="Total cumulative active training target"
    )
    parser.add_argument("--reserve-minutes", type=float, default=8)
    parser.add_argument("--seed", type=int, default=73106)
    parser.add_argument("--namespace", type=int, default=2026120120)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--collector", choices=("python", "native"), default="native")
    parser.add_argument(
        "--workers", type=int, default=0, help="Zero benchmarks 32/64 arenas with 4/8 threads"
    )
    parser.add_argument("--sim-threads", type=int, default=8)
    parser.add_argument("--rollout", type=int, default=32768)
    parser.add_argument("--benchmark-repeats", type=int, default=2)
    parser.add_argument("--strong-validation", action="store_true")
    parser.add_argument("--drill-fraction", type=float, default=0.1)
    parser.add_argument("--rehearsal-data", type=Path)
    parser.add_argument("--rehearsal-coefficient", type=float, default=0.0)
    parser.add_argument(
        "--jump-validation",
        action="store_true",
        help="Gate selection on retained jump-shot and ground shooting ability",
    )
    parser.add_argument("--league", action="store_true")
    parser.add_argument(
        "--league-anchors",
        nargs="+",
        type=Path,
        default=[
            Path("results/shooting-20261201/control/selection.json"),
            Path("results/practice-native-20261201/selection.json"),
            Path("results/playable-20261201/selection.json"),
        ],
    )
    parser.add_argument("--league-rolling-limit", type=int, default=3)
    parser.add_argument("--keep-recent-recoveries", type=int, default=6)
    parser.add_argument("--keep-every-recoveries", type=int, default=30)
    parser.add_argument("--reward-profile", choices=REWARD_PROFILES, default="development_v1")
    parser.add_argument("--start-profile", choices=START_PROFILES, default="development_v1")
    parser.add_argument("--max-transitions", type=int, default=0)
    parser.add_argument("--evaluate-every-transitions", type=int, default=0)
    parser.add_argument("--snapshot-every-transitions", type=int, default=0)
    parser.add_argument(
        "--defer-final",
        action="store_true",
        help="Freeze validation selection; coordinator runs final later",
    )
    parser.add_argument("--checkpoint-seconds", type=float, default=60)
    parser.add_argument("--evaluate-every-seconds", type=float, default=300)
    parser.add_argument("--validation-matches", type=int, default=12, help="Per opponent")
    parser.add_argument("--validation-seconds", type=float, default=120)
    parser.add_argument(
        "--final-matches",
        type=int,
        default=12,
        help="Per opponent; same paired schedule for baseline",
    )
    parser.add_argument("--final-seconds", type=float, default=180)
    args = parser.parse_args()
    if args.output.exists() or args.results.exists():
        parser.error("Output/results must be new")
    if (
        not 0 < args.drill_fraction <= 1
        or args.rehearsal_coefficient < 0
        or (args.rehearsal_coefficient > 0 and not args.rehearsal_data)
        or args.league_rolling_limit < 1
        or args.keep_recent_recoveries < 0
        or args.keep_every_recoveries < 0
        or args.snapshot_every_transitions < 0
        or args.max_transitions < 0
        or args.evaluate_every_transitions < 0
        or args.workers < 0
        or args.seed < 0
        or args.namespace < 0
        or args.rollout < 256
        or args.minutes <= args.reserve_minutes
        or min(
            args.train_minutes,
            args.reserve_minutes,
            args.sim_threads,
            args.benchmark_repeats,
            args.checkpoint_seconds,
            args.evaluate_every_seconds,
            args.validation_seconds,
            args.final_seconds,
        )
        <= 0
        or args.validation_matches < 2
        or args.final_matches < 2
        or args.validation_matches % 2
        or args.final_matches % 2
    ):
        parser.error(
            "Use positive limits, even match counts, and workflow cap greater than reserve"
        )
    run(args)


if __name__ == "__main__":
    main()
