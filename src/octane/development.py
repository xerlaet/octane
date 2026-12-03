"""One-seed, wall-clock-budgeted development training, isolated from the reward study.

CPU RocketSim workers, batched CPU/GPU policy inference, imitation warm start,
explicit on-policy PPO/GAE, fresh validation selection and a separate final schedule.
"""

import argparse
import csv
import hashlib
import json
import random
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from octane.development_env import COMPONENTS, GAMMA, EnvPool
from octane.observations import ACTION_SHA256, OBSERVATION_SIZE, OBSERVATION_VERSION

REHEARSAL_BATCH_SIZE = 256
REHEARSAL_DIAGNOSTIC_SIZE = 1024


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def make_actor(device="cpu"):
    import torch
    from rlgym_ppo.ppo import DiscreteFF

    class LogitPolicy(DiscreteFF):
        def forward(self, observations):
            return self.model(observations)

    actor = LogitPolicy(OBSERVATION_SIZE, 90, [512, 512, 256], device)
    # Train using stable log-softmax logits. Parameter keys remain compatible
    # with the shared loader, which restores the parameter-free final Softmax.
    actor.model[-1] = torch.nn.Identity()
    return actor


def gae(rewards, values, next_values, terminals, ended, gamma=GAMMA, lam=0.95):
    """Vector trajectories, explicit terminal masking and timeout bootstrap.

    ended stops recursion across resets; only true terminal suppresses bootstrap.
    Opponents are masked out AFTER GAE so trajectories never splice across cars.
    """
    advantages = np.zeros_like(rewards)
    carry = np.zeros(rewards.shape[1], dtype=np.float32)
    for step in range(len(rewards) - 1, -1, -1):
        delta = rewards[step] + gamma * next_values[step] * (1 - terminals[step]) - values[step]
        carry = delta + gamma * lam * (1 - ended[step]) * carry
        advantages[step] = carry
    return advantages, advantages + values


def save_checkpoint(root, name, actor, critic, actor_optimizer, critic_optimizer, info):
    import torch

    target = root / "checkpoints" / str(name)
    target.mkdir(parents=True, exist_ok=False)
    torch.save(actor.state_dict(), target / "PPO_POLICY.pt")
    torch.save(critic.state_dict(), target / "PPO_VALUE_NET.pt")
    torch.save(actor_optimizer.state_dict(), target / "PPO_POLICY_OPTIMIZER.pt")
    torch.save(critic_optimizer.state_dict(), target / "PPO_VALUE_OPTIMIZER.pt")
    write_json(target / "progress.json", info)
    return target


def inference(actor, obs, device, sample=False):
    import torch

    with torch.inference_mode():
        logits = actor(torch.as_tensor(obs, dtype=torch.float32, device=device))
        if sample:
            distribution = torch.distributions.Categorical(logits=logits)
            actions = distribution.sample()
            return actions.cpu().numpy(), distribution.log_prob(actions).cpu().numpy()
        return logits.argmax(-1).cpu().numpy()


def make_pool(
    workers,
    seed,
    collector="python",
    threads=8,
    reward_profile="development_v1",
    start_profile="development_v1",
    drill_fraction=0.1,
):
    if collector == "native":
        from octane.native_env import NativeEnvPool

        try:
            return NativeEnvPool(
                workers,
                seed,
                threads=min(workers, threads),
                reward_profile=reward_profile,
                start_profile=start_profile,
                drill_fraction=drill_fraction,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Native collector is not built; follow docs/NATIVE_COLLECTION.md"
            ) from exc
    return EnvPool(workers, seed, reward_profile, start_profile)


def benchmark(seed, seconds, deadline, collector="python", threads=8):
    """Same neural workload and per-second reward code as the actual training pool."""
    import torch

    rows = []
    # Keep benchmark bounded. Each candidate gets startup + a short timed sample.
    for workers in (12, 32, 64, 128) if collector == "native" else (4, 8, 12):
        if time.monotonic() >= deadline:
            break
        with_pool = make_pool(workers, seed, collector, threads)
        try:
            for device in ("cpu", "cuda"):
                if device == "cuda" and not torch.cuda.is_available():
                    continue
                actor = make_actor(device)
                for _ in range(3):
                    with_pool.step(inference(actor, with_pool.observations, device), 0)
                begin = time.monotonic()
                count = 0
                while time.monotonic() - begin < seconds and time.monotonic() < deadline:
                    with_pool.step(inference(actor, with_pool.observations, device), 0)
                    count += workers * 2
                elapsed = time.monotonic() - begin
                row = {
                    "workers": workers,
                    "collector": collector,
                    "sim_threads": min(workers, threads) if collector == "native" else workers,
                    "inference_device": device,
                    "transitions_per_second": count / max(elapsed, 0.001),
                }
                rows.append(row)
                print("BENCHMARK " + json.dumps(row), flush=True)
                del actor
        finally:
            with_pool.close()
    if not rows:
        raise RuntimeError("No throughput benchmark completed")
    return max(rows, key=lambda x: x["transitions_per_second"]), rows


def warm_start(pool, actor, optimizer, device, deadline, rng):
    """Teacher labels only initialize the neural net; held-out rollout follows."""
    import torch

    observations, labels = [], []
    count = 0
    data_deadline = deadline - min(30, max(1, (deadline - time.monotonic()) * 0.3))
    while count < 100_000 and time.monotonic() < data_deadline:
        observations.append(pool.observations.copy())
        labels.append(pool.teachers.copy())
        actions = pool.teachers.copy()
        # Add recoverable mistakes to broaden state coverage; labels always
        # describe what the frozen teacher would do at the current observation.
        noise = rng.random(len(actions)) < 0.08
        actions[noise] = rng.integers(90, size=noise.sum())
        pool.step(actions, 0)
        count += len(actions)
    if not observations:
        raise RuntimeError("Warm-start deadline expired before data collection")
    x = np.concatenate(observations)
    y = np.concatenate(labels)
    split = max(1, int(len(y) * 0.85))
    train_x = torch.as_tensor(x[:split], device=device)
    train_y = torch.as_tensor(y[:split], device=device)
    val_x = torch.as_tensor(x[split:], device=device)
    val_y = torch.as_tensor(y[split:], device=device)
    updates = 0
    accuracy = 0.0
    actor.train()
    while updates < 3000 and time.monotonic() < deadline:
        indices = torch.as_tensor(rng.integers(split, size=min(2048, split)), device=device)
        logits = actor(train_x[indices])
        loss = torch.nn.functional.cross_entropy(logits, train_y[indices], label_smoothing=0.08)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
        optimizer.step()
        updates += 1
        if updates % 100 == 0:
            with torch.no_grad():
                accuracy = float((actor(val_x).argmax(-1) == val_y).float().mean())
            print(f"IMITATION updates={updates} heldout_action_accuracy={accuracy:.3f}", flush=True)
            if accuracy >= 0.985 and updates >= 400:
                break
    actor.eval()
    return {
        "samples": len(y),
        "updates": updates,
        "heldout_action_accuracy": accuracy,
        "holdout": "last 15% of collected sequence; NOT independent match evidence",
    }


def source_policy_kl(actor, observations, probabilities):
    """Compare fixed source probabilities with the current actor distribution."""
    import torch.nn.functional as functional

    return functional.kl_div(
        actor(observations).log_softmax(-1), probabilities, reduction="batchmean"
    )


def update_ppo(
    actor,
    critic,
    actor_optimizer,
    critic_optimizer,
    rollout,
    device,
    rng,
    fraction,
    *,
    learning_rate_start=2e-4,
    learning_rate_end=5e-5,
    entropy_start=0.005,
    entropy_end=0.001,
    teacher_enabled=True,
    rehearsal=None,
    rehearsal_coefficient=0.0,
):
    import torch

    obs, actions, old_logs, old_values, rewards, next_values, terminals, ended, masks, teachers = (
        rollout
    )
    advantages, returns = gae(rewards, old_values, next_values, terminals, ended)
    mask = masks.reshape(-1).astype(bool)
    arrays = [
        obs.reshape(-1, OBSERVATION_SIZE)[mask],
        actions.reshape(-1)[mask],
        old_logs.reshape(-1)[mask],
        returns.reshape(-1)[mask],
        advantages.reshape(-1)[mask],
        teachers.reshape(-1)[mask],
    ]
    x, acts, old_log, targets, adv, labels = [torch.as_tensor(a, device=device) for a in arrays]
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    actor.train()
    critic.train()
    # Early teacher regularization decays to zero; it is not a scripted fallback.
    bc_coefficient = 0.05 * max(0, 1 - fraction * 2) if teacher_enabled else 0.0
    entropy_coefficient = entropy_start * (1 - fraction) + entropy_end * fraction
    learning_rate = learning_rate_start * (1 - fraction) + learning_rate_end * fraction
    for optimizer in (actor_optimizer, critic_optimizer):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
    updates = 0
    gradient_norm = 0.0
    early_stopped = False
    for _ in range(3):
        order = rng.permutation(len(acts))
        for start in range(0, len(order), 8192):
            batch = order[start : start + 8192]
            if len(batch) < 256:
                continue
            actor_optimizer.zero_grad()
            critic_optimizer.zero_grad()
            for begin in range(0, len(batch), 2048):
                idx = batch[begin : begin + 2048]
                distribution = torch.distributions.Categorical(logits=actor(x[idx]))
                log = distribution.log_prob(acts[idx])
                ratio = (log - old_log[idx]).exp()
                objective = torch.minimum(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx])
                entropy = distribution.entropy().mean()
                imitation = (
                    torch.nn.functional.cross_entropy(distribution.logits, labels[idx])
                    if bc_coefficient
                    else 0.0
                )
                policy_loss = (
                    -objective.mean() - entropy_coefficient * entropy + bc_coefficient * imitation
                )
                if rehearsal_coefficient:
                    replay_obs, replay_probabilities = rehearsal
                    # Deterministic cycling avoids changing the on-policy RNG stream.
                    replay_idx = (
                        torch.arange(REHEARSAL_BATCH_SIZE, device=device)
                        + updates * REHEARSAL_BATCH_SIZE
                        + begin // 8
                    ) % len(replay_obs)
                    retention_loss = source_policy_kl(
                        actor, replay_obs[replay_idx], replay_probabilities[replay_idx]
                    )
                    policy_loss = policy_loss + rehearsal_coefficient * retention_loss
                value_loss = 0.5 * torch.nn.functional.smooth_l1_loss(
                    critic(x[idx]).flatten(), targets[idx]
                )
                weight = len(idx) / len(batch)
                (policy_loss * weight).backward()
                (value_loss * weight).backward()
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5))
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
            actor_optimizer.step()
            critic_optimizer.step()
            updates += 1
            with torch.no_grad():
                probe = slice(0, min(2048, len(acts)))
                new_log = torch.distributions.Categorical(logits=actor(x[probe])).log_prob(
                    acts[probe]
                )
                change = new_log - old_log[probe]
                if float(((change.exp() - 1) - change).mean()) > 0.04:
                    early_stopped = True
                    break
        if early_stopped:
            break
    actor.eval()
    critic.eval()
    with torch.no_grad():
        # Measure drift after optimization against the rollout behavior policy.
        idx = torch.as_tensor(
            rng.choice(len(acts), min(8192, len(acts)), replace=False), device=device
        )
        dist = torch.distributions.Categorical(logits=actor(x[idx]))
        log_ratio = dist.log_prob(acts[idx]) - old_log[idx]
        kl = float(((log_ratio.exp() - 1) - log_ratio).mean())
        clip_fraction = float(((log_ratio.exp() - 1).abs() > 0.2).float().mean())
        entropy = float(dist.entropy().mean())
        value_loss = float(
            torch.nn.functional.smooth_l1_loss(critic(x[idx]).flatten(), targets[idx])
        )
    for model in (actor, critic):
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise RuntimeError("Non-finite model parameters")
    rehearsal_kl = 0.0
    if rehearsal is not None:
        with torch.no_grad():
            replay_obs, replay_probabilities = rehearsal
            rehearsal_kl = float(
                source_policy_kl(
                    actor,
                    replay_obs[:REHEARSAL_DIAGNOSTIC_SIZE],
                    replay_probabilities[:REHEARSAL_DIAGNOSTIC_SIZE],
                )
            )
    return {
        "optimizer_steps": updates,
        "kl_early_stop": int(early_stopped),
        "post_update_kl": kl,
        "clip_fraction": clip_fraction,
        "entropy": entropy,
        "critic_huber": value_loss,
        "gradient_norm": gradient_norm,
        "advantage_std": float(np.std(arrays[4])),
        "learning_rate": learning_rate,
        "entropy_coefficient": entropy_coefficient,
        "teacher_coefficient": bc_coefficient,
        "train_transitions": int(mask.sum()),
        "rehearsal_coefficient": rehearsal_coefficient,
        "rehearsal_kl": rehearsal_kl,
    }


def evaluate(
    checkpoint,
    old_checkpoint,
    entries,
    seconds,
    destination=None,
    record=False,
    deadline=None,
    should_stop=None,
    shot_metrics=False,
    opponent_checkpoints=None,
):
    from octane.environment import build_env
    from octane.evaluate import play_match, summarize
    from octane.opponents import BallChaser
    from octane.policy import SavedPolicy
    from octane.replay import ReplayRecorder

    env = build_env(evaluation=True)
    rows = []
    try:
        policy = SavedPolicy(checkpoint)
        for i, entry in enumerate(entries):
            if (deadline is not None and time.monotonic() >= deadline) or (
                should_stop and should_stop()
            ):
                break
            if entry["opponent"] == "ball_chaser_v1":
                opponent = BallChaser()
            else:
                paths = {"old_shaped_101": old_checkpoint, **(opponent_checkpoints or {})}
                if entry["opponent"] not in paths:
                    raise ValueError("Unknown evaluation opponent")
                opponent = SavedPolicy(paths[entry["opponent"]])
            touches = [0, 0]
            first_touch = [None, None]
            recorder = (
                ReplayRecorder(entry["policy_team"])
                if record and i in (0, len(entries) // 2)
                else None
            )

            shot_totals = np.zeros((2, 5))
            previous_velocity = None
            previous_tick = -1

            def observe(state, elapsed, scores):
                nonlocal previous_velocity, previous_tick
                if state.tick_count <= previous_tick:
                    previous_velocity = None
                if recorder:
                    recorder(state, elapsed, scores)
                for car in state.cars.values():
                    if car.ball_touches > 0:
                        touches[car.team_num] += 1
                        if first_touch[car.team_num] is None:
                            first_touch[car.team_num] = elapsed
                        if shot_metrics and previous_velocity is not None:
                            from octane.shooting import contact_diagnostics

                            shot_totals[car.team_num] += contact_diagnostics(
                                state.ball.position,
                                previous_velocity,
                                state.ball.linear_velocity,
                                1 if car.team_num == 0 else -1,
                                True,
                            )
                previous_velocity = state.ball.linear_velocity.copy()
                previous_tick = state.tick_count

            result = play_match(
                env,
                policy,
                opponent,
                entry["seed"],
                entry["policy_team"],
                seconds,
                observer=observe,
            )
            row = {
                **entry,
                **result,
                "touches": touches[entry["policy_team"]],
                "first_touch_seconds": first_touch[entry["policy_team"]],
            }
            if shot_metrics:
                row.update(
                    dict(
                        zip(
                            (
                                "on_target_touches",
                                "own_target_touches",
                                "quality_gain_sum",
                                "on_target_speed_sum",
                                "wide_touches",
                            ),
                            map(float, shot_totals[entry["policy_team"]]),
                            strict=True,
                        )
                    )
                )
            rows.append(row)
            if recorder and destination:
                recorder.save(Path(destination) / f"match-{i:03d}", row)
        summary = summarize(rows) if rows else {}
        summary["by_opponent"] = {
            name: summarize([r for r in rows if r["opponent"] == name])
            for name in sorted({r["opponent"] for r in rows})
        }
        summary["touches_per_minute"] = sum(r["touches"] for r in rows) / max(
            sum(r["simulated_seconds"] for r in rows) / 60, 1e-6
        )
        summary["matches_with_contact"] = sum(r["touches"] > 0 for r in rows)
        if shot_metrics:
            count = max(sum(r["touches"] for r in rows), 1)
            summary["on_target_touch_fraction"] = sum(r["on_target_touches"] for r in rows) / count
            summary["own_target_touch_fraction"] = (
                sum(r["own_target_touches"] for r in rows) / count
            )
            summary["wide_touch_fraction"] = sum(r["wide_touches"] for r in rows) / count
        return {
            "summary": summary,
            "matches": rows,
            "checkpoint": str(Path(checkpoint).resolve()),
            "expected_matches": len(entries),
            "complete": len(rows) == len(entries),
        }
    finally:
        env.close()


def schedule(seed, namespace, matches):
    rows = []
    for opponent_index, opponent in enumerate(("ball_chaser_v1", "old_shaped_101")):
        for i in range(matches):
            match_seed = int(
                np.random.SeedSequence([seed, namespace, opponent_index, i // 2]).generate_state(1)[
                    0
                ]
            )
            rows.append(
                {"opponent": opponent, "match": i, "seed": match_seed, "policy_team": i % 2}
            )
    return rows


def run(args):
    import torch
    from rlgym_ppo.ppo import ValueEstimator

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if not torch.cuda.is_available() and args.device == "cuda":
        raise RuntimeError("CUDA unavailable; check host permissions/driver")
    device = args.device
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + args.minutes * 60
    train_end = started + args.minutes * 60 * 0.82
    # Schedules and historical comparison checkpoint frozen before any training/evaluation.
    frozen = json.loads(Path("results/reward-study/frozen_selection.json").read_text())
    old = next(
        r for r in frozen["selected"] if r["condition"] == "shaped" and r["training_seed"] == 101
    )
    if (
        hashlib.sha256((Path(old["checkpoint"]) / "PPO_POLICY.pt").read_bytes()).hexdigest()
        != old["sha256"]
    ):
        raise ValueError("Historical comparison checkpoint changed")
    validation = schedule(args.seed, 202612010, 4)
    final_schedule = schedule(args.seed, 202612011, 12)
    config = {
        "hidden_sizes": [512, 512, 256],
        "observation_version": OBSERVATION_VERSION,
        "observation_size": OBSERVATION_SIZE,
        "action_sha256": ACTION_SHA256,
        "seed": args.seed,
        "device": device,
        "collector": args.collector,
        "gamma": GAMMA,
        "gae_lambda": 0.95,
        "rollout_transitions": args.rollout,
        "ppo_batch_size": 8192,
        "microbatch_size": 2048,
        "epochs": 3,
        "wall_clock_minutes": args.minutes,
        "reward_components": list(COMPONENTS),
        "reward_weights": {
            "goal": 10,
            "touch_stage0": 1,
            "touch_later": 0.25,
            "approach_per_second_stage0": 0.75,
            "approach_later": 0.25,
            "face_per_second_stage0": 0.1,
            "face_later": 0.02,
            "directed_touch_impulse_stage0": 0.5,
            "directed_touch_impulse_later": 2,
            "potential_stage0": 1,
            "potential_later": 3,
            "boost_sqrt_gain": 0.2,
            "aerial_contact_stage2": 0.5,
        },
        "opponents": (
            "episode mixture of current self-play, frozen latest checkpoint and ball_chaser_v1"
        ),
        "imitation": (
            "100k teacher-labeled transitions; label smoothing .08; PPO auxiliary coefficient"
            " .05 decays to zero"
        ),
        "stage_thresholds": (
            "stage1: >=8 learner contacts/min over 3 rollouts; stage2: >=.5 goals/min and >=8"
            " contacts/min over 5 rollouts, >=1M transitions"
        ),
        "target_kl": 0.04,
        "learning_rate": "linear 2e-4 to 5e-5",
        "entropy_coefficient": "linear .005 to .001",
        "selection": "validation win rate, goal differential, touches/minute, earliest checkpoint",
    }
    metadata = {
        "config": config,
        "started_utc": datetime.now(UTC).isoformat(),
        "old_checkpoint": old,
        "validation": validation,
        "validation_seconds": 120,
        "final_schedule": final_schedule,
        "final_seconds": 180,
        "final_accessed": False,
        "note": (
            "Single-seed engineering development run, not a reward ablation or "
            "independent-seed study."
        ),
    }
    write_json(root / "metadata.json", metadata)
    snapshot = root / "source_snapshot"
    shutil.copytree(
        Path(__file__).parent, snapshot / "octane", ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copy("uv.lock", snapshot / "uv.lock")
    if args.collector == "native":
        from octane.native_env import build_info

        config["native_build"] = build_info()
        shutil.copytree(Path(__file__).resolve().parents[2] / "native", snapshot / "native")
    best_config, benchmarks = benchmark(
        args.seed,
        args.benchmark_seconds,
        min(deadline, started + 180),
        args.collector,
        args.sim_threads,
    )
    write_json(root / "benchmark.json", benchmarks)
    workers = best_config["workers"]
    infer_device = best_config["inference_device"]
    config.update(
        {
            "workers": workers,
            "inference_device": infer_device,
            "sim_threads": min(workers, args.sim_threads)
            if args.collector == "native"
            else workers,
        }
    )
    write_json(root / "metadata.json", metadata)
    actor = make_actor(device)
    critic = ValueEstimator(OBSERVATION_SIZE, [512, 512, 256], device).to(device)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=2e-4, eps=1e-5)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=2e-4, eps=1e-5)
    pool = make_pool(workers, args.seed, args.collector, args.sim_threads)
    metrics = []
    checkpoints = []
    stage = 0
    transitions = 0
    updates = 0
    best = None
    best_score = None
    try:
        warm_info = warm_start(
            pool,
            actor,
            actor_optimizer,
            device,
            min(train_end, time.monotonic() + args.warmup_seconds),
            rng,
        )
        write_json(root / "imitation.json", warm_info)
        # Teacher optimizer momentum is not carried into PPO.
        actor_optimizer = torch.optim.Adam(actor.parameters(), lr=2e-4, eps=1e-5)
        initial = save_checkpoint(
            root,
            "warm-start",
            actor,
            critic,
            actor_optimizer,
            critic_optimizer,
            {"transitions": 0, "stage": 0},
        )
        initial_eval = evaluate(initial, old["checkpoint"], validation, 120, deadline=deadline)
        write_json(root / "validation-warm-start.json", initial_eval)
        best, best_score = initial, selection_score(initial_eval)
        checkpoints.append(initial_eval)
        inference_actor = make_actor(infer_device)
        frozen_actor = make_actor(infer_device)
        frozen_actor.load_state_dict(actor.state_dict())
        opponent_modes = np.zeros(workers, dtype=int)
        policy_teams = rng.integers(2, size=workers)

        def choose_mode(i):
            # 0=self play, 1=script, 2=frozen. Both train in self play only.
            opponent_modes[i] = rng.choice(
                3, p=([0.15, 0.75, 0.10] if stage == 0 else [0.4, 0.4, 0.2])
            )
            policy_teams[i] = rng.integers(2)

        for i in range(workers):
            choose_mode(i)
        next_evaluation = time.monotonic() + args.evaluate_every_seconds
        next_snapshot = time.monotonic() + 300
        with (root / "metrics.csv").open("w", newline="") as stream:
            writer = None
            while time.monotonic() < train_end:
                inference_actor.load_state_dict(actor.state_dict())
                inference_actor.eval()
                rollout_lists = [[] for _ in range(10)]
                contact_sum = 0.0
                goal_sum = 0.0
                exposure = 0
                component_sum = np.zeros(len(COMPONENTS))
                collection_start = time.monotonic()
                # Fixed rollout lengths; independent GAE along each car trajectory.
                vector_steps = max(16, args.rollout // (workers * 2))
                for _ in range(vector_steps):
                    if time.monotonic() >= train_end and len(rollout_lists[0]) >= 16:
                        break
                    obs = pool.observations.copy()
                    teacher = pool.teachers.copy()
                    actions, logs = inference(inference_actor, obs, infer_device, sample=True)
                    mask = np.ones(workers * 2, dtype=np.float32)
                    frozen_actions = (
                        inference(frozen_actor, obs, infer_device)
                        if np.any(opponent_modes == 2)
                        else None
                    )
                    for i, mode in enumerate(opponent_modes):
                        if mode:
                            index = 2 * i + (1 - policy_teams[i])
                            actions[index] = teacher[index] if mode == 1 else frozen_actions[index]
                            mask[index] = 0
                    values = np.zeros(len(actions), dtype=np.float32)
                    outputs = pool.step(actions, stage)
                    rewards = np.concatenate([o[2] for o in outputs])
                    terminal = np.repeat([o[3] for o in outputs], 2).astype(np.float32)
                    ended = np.repeat([o[4] for o in outputs], 2).astype(np.float32)
                    terminal_obs = np.concatenate([o[5] for o in outputs])
                    next_values = terminal_obs
                    for target, item in zip(
                        rollout_lists,
                        (
                            obs,
                            actions,
                            logs,
                            values,
                            rewards,
                            next_values,
                            terminal,
                            ended,
                            mask,
                            teacher,
                        ),
                        strict=True,
                    ):
                        target.append(item)
                    contact_sum += float((np.concatenate([o[6] for o in outputs]) * mask).sum())
                    goal_sum += float((np.concatenate([o[7] for o in outputs]) * mask).sum())
                    component_sum += (np.concatenate([o[8] for o in outputs]) * mask[:, None]).sum(
                        axis=0
                    )
                    exposure += int(mask.sum())
                    transitions += workers * 2
                    for i, output in enumerate(outputs):
                        if output[4]:
                            choose_mode(i)
                collected_time = time.monotonic() - collection_start
                rollout = [np.stack(x) for x in rollout_lists]
                # The critic is constant during collection. Evaluate all values
                # in large batches instead of two tiny GPU calls per env step.
                with torch.inference_mode():
                    for index in (0, 5):
                        flat = torch.as_tensor(
                            rollout[index].reshape(-1, OBSERVATION_SIZE), device=device
                        )
                        values = (
                            torch.cat([critic(chunk).flatten() for chunk in flat.split(8192)])
                            .cpu()
                            .numpy()
                        )
                        rollout[3 if index == 0 else 5] = values.reshape(rollout[1].shape)
                fraction = min(1.0, (time.monotonic() - started) / max(train_end - started, 1))
                report = update_ppo(
                    actor, critic, actor_optimizer, critic_optimizer, rollout, device, rng, fraction
                )
                updates += report["optimizer_steps"]
                learner_minutes = exposure / 15 / 60
                contact_rate = contact_sum / max(learner_minutes, 1e-6)
                goal_rate = goal_sum / max(learner_minutes, 1e-6)
                recent_contacts = [r["contacts_per_minute"] for r in metrics[-4:]] + [contact_rate]
                recent_goals = [r["goals_per_minute"] for r in metrics[-4:]] + [goal_rate]
                if stage == 0 and len(recent_contacts) >= 3 and np.mean(recent_contacts[-3:]) >= 8:
                    stage = 1
                elif (
                    stage == 1
                    and len(recent_goals) >= 5
                    and np.mean(recent_goals) >= 0.5
                    and np.mean(recent_contacts) >= 8
                    and transitions >= 1_000_000
                ):
                    stage = 2
                row = {
                    "elapsed_seconds": time.monotonic() - started,
                    "transitions": transitions,
                    "stage": stage,
                    "collection_sps": rollout[0].shape[0] * workers * 2 / collected_time,
                    "overall_sps": rollout[0].shape[0]
                    * workers
                    * 2
                    / (time.monotonic() - collection_start),
                    "contacts_per_minute": contact_rate,
                    "goals_per_minute": goal_rate,
                    "total_optimizer_steps": updates,
                    **report,
                    **{
                        f"reward_{name}_per_minute": float(value / max(learner_minutes, 1e-6))
                        for name, value in zip(COMPONENTS, component_sum, strict=True)
                    },
                }
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                metrics.append(row)
                print("TRAIN " + json.dumps(row), flush=True)
                if time.monotonic() >= next_snapshot:
                    frozen_actor.load_state_dict(actor.state_dict())
                    next_snapshot = time.monotonic() + 300
                if time.monotonic() >= next_evaluation or time.monotonic() >= train_end:
                    checkpoint = save_checkpoint(
                        root, transitions, actor, critic, actor_optimizer, critic_optimizer, row
                    )
                    result = evaluate(
                        checkpoint, old["checkpoint"], validation, 120, deadline=deadline
                    )
                    write_json(root / f"validation-{transitions}.json", result)
                    checkpoints.append(result)
                    if selection_score(result) > best_score:
                        best, best_score = checkpoint, selection_score(result)
                    print("VALIDATION " + json.dumps(result["summary"]), flush=True)
                    next_evaluation = time.monotonic() + args.evaluate_every_seconds
            # Always save actual final weights, even if validation selected an earlier model.
            latest = root / "checkpoints" / str(transitions)
            if not latest.exists():
                latest = save_checkpoint(
                    root,
                    transitions,
                    actor,
                    critic,
                    actor_optimizer,
                    critic_optimizer,
                    metrics[-1] if metrics else {},
                )
                result = evaluate(latest, old["checkpoint"], validation, 120, deadline=deadline)
                write_json(root / f"validation-{transitions}.json", result)
                checkpoints.append(result)
                if selection_score(result) > best_score:
                    best, best_score = latest, selection_score(result)
    finally:
        pool.close()
    selection = {
        "checkpoint": str(best.resolve()),
        "sha256": hashlib.sha256((best / "PPO_POLICY.pt").read_bytes()).hexdigest(),
        "validation_score": best_score,
        "rule": config["selection"],
        "config": config,
        "frozen_before_final": True,
    }
    write_json(root / "selection.json", selection)
    metadata["final_accessed"] = True
    write_json(root / "metadata.json", metadata)
    final = evaluate(
        best,
        old["checkpoint"],
        final_schedule,
        180,
        root / "replays",
        record=True,
        deadline=deadline,
    )
    write_json(root / "final_evaluation.json", final)
    write_json(
        root / "summary.json",
        {
            "status": "complete"
            if len(final["matches"]) == len(final_schedule)
            else "time_limited",
            "elapsed_seconds": time.monotonic() - started,
            "transitions": transitions,
            "optimizer_steps": updates,
            "selected_checkpoint": str(best),
            "final": final["summary"],
        },
    )
    results = args.results.resolve()
    results.mkdir(parents=True, exist_ok=False)
    for name in (
        "metadata.json",
        "benchmark.json",
        "imitation.json",
        "selection.json",
        "final_evaluation.json",
        "summary.json",
        "metrics.csv",
    ):
        shutil.copy(root / name, results / name)
    for path in root.glob("validation-*.json"):
        shutil.copy(path, results / path.name)
    if (root / "replays").exists():
        shutil.copytree(root / "replays", results / "replays")
    print("COMPLETE " + json.dumps(json.loads((root / "summary.json").read_text())), flush=True)


def selection_score(result):
    summary = result["summary"]
    if not result.get("complete", True):
        return (-1, -1000, -1)
    return (
        summary.get("win_rate", -1),
        summary.get("average_goal_difference", -1000),
        summary.get("touches_per_minute", -1),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=55)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--rollout", type=int, default=32768)
    parser.add_argument("--collector", choices=("python", "native"), default="python")
    parser.add_argument("--sim-threads", type=int, default=8)
    parser.add_argument("--benchmark-seconds", type=float, default=2)
    parser.add_argument("--warmup-seconds", type=float, default=180)
    parser.add_argument("--evaluate-every-seconds", type=float, default=360)
    args = parser.parse_args()
    if (
        args.sim_threads < 1
        or args.minutes <= 0
        or args.rollout < 256
        or args.warmup_seconds < 1
        or args.benchmark_seconds <= 0
        or args.evaluate_every_seconds <= 0
    ):
        parser.error("Use positive timing limits and at least 256 rollout transitions")
    if args.results.exists() or args.output.exists():
        parser.error("Output/results paths must be new")
    run(args)


if __name__ == "__main__":
    main()
