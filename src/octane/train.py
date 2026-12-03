"""PPO pilots with configurable rewards, CSV metrics, and checkpoint resume."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
import tomllib
from contextlib import ExitStack
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from unittest.mock import patch

from octane.environment import build_training_env
from octane.rewards import DEFAULT_WEIGHTS, StudyReward

DEFAULTS = {
    "checkpoints_to_keep": 20,
    "ppo_epochs": 1,
    "entropy_coefficient": 0.01,
    "policy_lr": 5e-5,
    "critic_lr": 5e-5,
}


def normalize_config(config):
    config = {**DEFAULTS, **config}
    config.setdefault("rewards", dict(DEFAULT_WEIGHTS))
    config.setdefault("checkpoint_every", config["batch_size"])
    for key in (
        "workers",
        "timesteps",
        "batch_size",
        "minibatch_size",
        "checkpoint_every",
        "ppo_epochs",
        "checkpoints_to_keep",
    ):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if config["batch_size"] % config["minibatch_size"]:
        raise ValueError("batch_size must be divisible by minibatch_size")
    if config["timesteps"] < config["batch_size"]:
        raise ValueError("Need at least one full batch of timesteps")
    if not config["hidden_sizes"] or any(
        type(n) is not int or n < 1 for n in config["hidden_sizes"]
    ):
        raise ValueError("hidden_sizes must contain positive integers")
    if config["device"] not in ("cpu", "cuda", "auto"):
        raise ValueError("device must be cpu, cuda, or auto")
    for name in ("policy_lr", "critic_lr", "entropy_coefficient"):
        if not math.isfinite(config[name]) or config[name] < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    StudyReward(config["rewards"])
    return config


def check_resume(config, checkpoint):
    old = normalize_config(
        json.loads((checkpoint.parent.parent / "metadata.json").read_text())["config"]
    )
    allowed = {"timesteps", "device", "checkpoint_every", "checkpoints_to_keep"}
    differences = [
        k for k in set(config) | set(old) if k not in allowed and config.get(k) != old.get(k)
    ]
    if differences:
        raise ValueError(f"Resume changes training settings: {', '.join(sorted(differences))}")
    bookkeeping = json.loads((checkpoint / "BOOK_KEEPING_VARS.json").read_text())
    if config["timesteps"] <= bookkeeping["cumulative_timesteps"]:
        raise ValueError("--timesteps must exceed the checkpoint's cumulative timestep count")


class NoKeyboard:
    """The pinned PPO learner otherwise requires a terminal even for batch jobs."""

    def kbhit(self):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--keep-checkpoints", type=int)
    parser.add_argument(
        "--timesteps", type=int, help="Total target, including steps before --resume"
    )
    parser.add_argument(
        "--resume", type=Path, help="Exact checkpoint folder; starts a new output run"
    )
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())
    for key in ("device", "seed", "timesteps"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    if args.keep_checkpoints is not None:
        config["checkpoints_to_keep"] = args.keep_checkpoints
    try:
        config = normalize_config(config)
        if args.resume:
            check_resume(config, args.resume.resolve())
    except (ValueError, KeyError, FileNotFoundError) as error:
        parser.error(str(error))

    import torch
    from rlgym_ppo import Learner
    from rlgym_ppo.util import reporting

    torch.set_num_threads(1)
    if config["device"] == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    run = Path("runs") / datetime.now(UTC).strftime(args.config.stem + "-%Y%m%dT%H%M%S%fZ")
    run.mkdir(parents=True)
    revision = (
        subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip()
        or "uncommitted"
    )
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, check=False
    ).stdout.strip()
    lock = Path("uv.lock")
    metadata = {
        "config": config,
        "git_revision": revision,
        "git_dirty": bool(dirty),
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None,
        "cuda_available": torch.cuda.is_available(),
        "resume_from": str(args.resume.resolve()) if args.resume else None,
        "note": "Both cars use the learning policy. Reward diagnostics average both teams.",
    }
    (run / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    started = time.perf_counter()
    learner = Learner(
        partial(
            build_training_env,
            reward_weights=config["rewards"],
            diagnostics_dir=str((run / "reward_components").resolve()),
        ),
        n_proc=config["workers"],
        min_inference_size=config["workers"],
        timestep_limit=config["timesteps"],
        ts_per_iteration=config["batch_size"],
        # One fresh batch per update; do not reuse old-policy transitions.
        exp_buffer_size=config["batch_size"],
        ppo_batch_size=config["batch_size"],
        ppo_minibatch_size=config["minibatch_size"],
        policy_layer_sizes=config["hidden_sizes"],
        critic_layer_sizes=config["hidden_sizes"],
        ppo_epochs=config["ppo_epochs"],
        ppo_ent_coef=config["entropy_coefficient"],
        policy_lr=config["policy_lr"],
        critic_lr=config["critic_lr"],
        standardize_returns=True,
        standardize_obs=False,
        random_seed=config["seed"],
        device=config["device"],
        log_to_wandb=False,
        load_wandb=False,
        checkpoint_load_folder=str(args.resume.resolve()) if args.resume else None,
        checkpoints_save_folder=str(run / "checkpoints"),
        add_unix_timestamp=False,
        save_every_ts=config["checkpoint_every"],
        n_checkpoints_to_keep=config["checkpoints_to_keep"],
    )
    original_report = reporting.report_metrics
    if not args.resume:
        learner.save(0)
    writer = None
    status = "complete"
    with (run / "metrics.csv").open("w", newline="") as stream, ExitStack() as stack:

        def report_metrics(loggable_metrics, debug_metrics=None, wandb_run=None):
            nonlocal writer
            row = dict(loggable_metrics)
            row["elapsed_seconds"] = time.perf_counter() - started
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            original_report(loggable_metrics, debug_metrics, wandb_run)

        # Small scoped bridges for the pinned upstream version, not source modifications.
        stack.enter_context(patch("rlgym_ppo.learner.reporting.report_metrics", report_metrics))
        if not sys.stdin.isatty():
            stack.enter_context(patch("rlgym_ppo.learner.KBHit", NoKeyboard))
        try:
            # The upstream public learn() swallows exceptions. Preserve failure exit codes.
            learner._learn()
            if learner.agent.cumulative_timesteps < config["timesteps"]:
                status = "stopped"
            learner.save(learner.agent.cumulative_timesteps)
        except KeyboardInterrupt:
            status = "interrupted"
            learner.save(learner.agent.cumulative_timesteps)
        finally:
            learner.cleanup()
    summary = {
        "status": status,
        "timesteps": learner.agent.cumulative_timesteps,
        "model_updates": learner.ppo_learner.cumulative_model_updates,
        "elapsed_seconds": time.perf_counter() - started,
        "run": str(run),
    }
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
