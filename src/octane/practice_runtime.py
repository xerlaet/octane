"""Recovery checkpoints and allocation-bounded on-policy collection for practice runs."""

import hashlib
import json
import os
import random
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import torch

from octane.development import inference, update_ppo, write_json
from octane.development_env import COMPONENTS
from octane.observations import ACTION_SHA256, OBSERVATION_SIZE, OBSERVATION_VERSION
from octane.policy import SavedPolicy

CONTRACT = {
    "hidden_sizes": [512, 512, 256],
    "observation_version": OBSERVATION_VERSION,
    "observation_size": OBSERVATION_SIZE,
    "action_sha256": ACTION_SHA256,
}
FILES = {
    "actor": "PPO_POLICY.pt",
    "critic": "PPO_VALUE_NET.pt",
    "actor_optimizer": "PPO_POLICY_OPTIMIZER.pt",
    "critic_optimizer": "PPO_VALUE_OPTIMIZER.pt",
}


def initial_rates(config, progress):
    """Preserve rates when initializing from legacy or recovery checkpoints."""
    fraction = min(
        1.0, progress.get("training_seconds", 0) / max(config.get("decay_seconds", 1), 1e-9)
    )
    return {
        "learning_rate_start": progress.get(
            "learning_rate",
            config.get("learning_rate_start", 7.5e-5) * (1 - fraction)
            + config.get("learning_rate_end", 5e-5) * fraction,
        ),
        "entropy_start": progress.get(
            "entropy_coefficient",
            config.get("entropy_start", 0.0016) * (1 - fraction)
            + config.get("entropy_end", 0.001) * fraction,
        ),
    }


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        write_json(temporary, value)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def random_state(rng):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "generator": rng.bit_generator.state,
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_random_state(state, rng):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    rng.bit_generator.state = state["generator"]
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def save_recovery(root, name, models, progress, settings, rng, pool=None):
    """Publish complete immutable checkpoint directory, then update its pointer."""
    root = Path(root)
    parent = root / "checkpoints"
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / str(name)
    if target.exists():
        raise FileExistsError(target)
    temporary = parent / f".{name}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir()
    try:
        for key, filename in FILES.items():
            torch.save(models[key].state_dict(), temporary / filename)
        payload = {
            "version": 1,
            "settings": settings,
            "progress": progress,
            "random": random_state(rng),
            "frozen": models["frozen"].state_dict(),
            "reset_rng": pool.reset_rng_states() if hasattr(pool, "reset_rng_states") else None,
            "simulator_restored": False,
            "league": models["league"].state_dict() if "league" in models else None,
        }
        torch.save(payload, temporary / "recovery.pt")
        write_json(temporary / "progress.json", progress)
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in temporary.iterdir()}
        write_json(temporary / "manifest.json", {"version": 1, "sha256": hashes})
        os.replace(temporary, target)
        atomic_json(
            root / "latest.json",
            {"checkpoint": str(target.resolve()), "sha256": hashes["PPO_POLICY.pt"]},
        )
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return target


def verified_recovery(checkpoint):
    checkpoint = Path(checkpoint)
    manifest = json.loads((checkpoint / "manifest.json").read_text())
    required = set(FILES.values()) | {"recovery.pt", "progress.json"}
    if not required.issubset(manifest["sha256"]):
        raise ValueError("Recovery manifest is incomplete")
    for name, digest in manifest["sha256"].items():
        if (
            Path(name).name != name
            or hashlib.sha256((checkpoint / name).read_bytes()).hexdigest() != digest
        ):
            raise ValueError(f"Recovery checksum mismatch: {name}")
    # Local project-generated payload includes Python/NumPy RNG states.
    payload = torch.load(checkpoint / "recovery.pt", map_location="cpu", weights_only=False)
    if payload["version"] != 1:
        raise ValueError("Unsupported recovery version")
    return payload


def load_models(checkpoint, models, *, resume=False, expected_settings=None):
    checkpoint = Path(checkpoint).resolve()
    loaded = SavedPolicy(checkpoint)  # Validates deployment contract and finiteness.
    if any(loaded.config.get(k) != v for k, v in CONTRACT.items()):
        raise ValueError("Initialization requires the development network contract")
    payload = verified_recovery(checkpoint) if resume else None
    if resume and payload["settings"] != expected_settings:
        raise ValueError("Resume settings differ; initialize a new experiment instead")
    for key, filename in FILES.items():
        if "optimizer" in key and not resume:
            continue
        models[key].load_state_dict(
            torch.load(checkpoint / filename, map_location="cpu", weights_only=True)
        )
    for key in ("actor", "critic"):
        if any(not torch.isfinite(p).all() for p in models[key].parameters()):
            raise ValueError(f"Nonfinite {key} checkpoint")
    models["frozen"].load_state_dict(payload["frozen"] if resume else models["actor"].state_dict())
    if resume and payload.get("league") is not None:
        models["league"].load_state_dict(payload["league"])
    return payload


class Rollout:
    def __init__(self, steps, workers):
        self.steps, self.workers = steps, workers
        shape = (steps, workers * 2)
        self.obs = np.empty((*shape, OBSERVATION_SIZE), np.float32)
        self.next_obs = np.empty_like(self.obs)
        self.actions = np.empty(shape, np.int64)
        self.labels = np.empty(shape, np.int64)
        self.logs = np.empty(shape, np.float32)
        self.rewards = np.empty(shape, np.float32)
        self.masks = np.empty(shape, np.float32)
        self.terminal = np.empty(shape, np.float32)
        self.ended = np.empty(shape, np.float32)

    def collect(
        self,
        pool,
        actor,
        frozen,
        device,
        rng,
        stage,
        modes,
        teams,
        should_stop=lambda: False,
        *,
        opponent_ids=None,
        probabilities=None,
    ):
        started = time.monotonic()
        timing = {"inference_seconds": 0.0, "environment_seconds": 0.0}
        contacts = goals = exposure = 0
        air_contacts = drill_exposure = 0
        components = np.zeros(len(COMPONENTS))
        shots = np.zeros(5)
        count = 0
        actor.eval()
        frozen.eval()
        for step in range(self.steps):
            if should_stop() and step >= 1:
                break
            obs = pool.observations
            self.obs[step] = obs
            self.labels[step] = pool.teachers
            begin = time.monotonic()
            actions, logs = inference(actor, obs, device, sample=True)
            indexes = 2 * np.arange(self.workers) + (1 - teams)
            fixed = modes != 0
            scripts = indexes[modes == 1]
            frozen_indexes = indexes[modes == 2]
            actions[scripts] = pool.teachers[scripts]
            if len(frozen_indexes):
                if opponent_ids is not None:
                    actions[frozen_indexes] = frozen.actions(
                        obs[frozen_indexes], opponent_ids[modes == 2]
                    )
                else:
                    actions[frozen_indexes] = inference(frozen, obs[frozen_indexes], device)
            mask = self.masks[step]
            mask.fill(1)
            mask[indexes[fixed]] = 0
            timing["inference_seconds"] += time.monotonic() - begin
            begin = time.monotonic()
            batch = pool.step_batch(actions, stage)
            timing["environment_seconds"] += time.monotonic() - begin
            self.actions[step], self.logs[step] = actions, logs
            self.rewards[step] = batch.rewards
            self.terminal[step] = np.repeat(batch.terminal, 2)
            self.ended[step] = np.repeat(batch.ended, 2)
            self.next_obs[step] = batch.terminal_observations
            contacts += float(batch.touches @ mask)
            goals += float(batch.goals @ mask)
            exposure += int(mask.sum())
            if batch.airborne_contacts is not None:
                air_contacts += float(batch.airborne_contacts @ mask)
            drill_exposure += int(
                (getattr(pool, "interception_mask", np.zeros(len(mask))) * mask).sum()
            )
            components += (batch.components * mask[:, None]).sum(axis=0)
            if batch.shot_diagnostics is not None:
                shots += (batch.shot_diagnostics * mask[:, None]).sum(axis=0)
            ended = np.flatnonzero(batch.ended)
            if len(ended):
                modes[ended] = rng.choice(
                    3,
                    size=len(ended),
                    p=(
                        probabilities
                        if probabilities is not None
                        else ([0.15, 0.75, 0.10] if stage == 0 else [0.4, 0.4, 0.2])
                    ),
                )
                teams[ended] = rng.integers(2, size=len(ended))
                drill = ended[
                    getattr(pool, "interception_workers", np.zeros(self.workers, dtype=bool))[ended]
                ]
                if len(drill):
                    modes[drill] = 1
                    teams[drill] = pool.interception_teams[drill]
                if opponent_ids is not None:
                    fixed_ended = ended[modes[ended] == 2]
                    opponent_ids[ended] = -1
                    opponent_ids[fixed_ended] = frozen.sample(rng, len(fixed_ended))
            count += 1
        timing.update(
            {
                "collection_seconds": time.monotonic() - started,
                "joint_transitions": count * self.workers * 2,
                "learner_transitions": exposure,
                "contacts": contacts,
                "airborne_contacts": air_contacts,
                "interception_learner_transitions": drill_exposure,
                "goals": goals,
                "components": components,
                "shot_diagnostics": shots,
                "steps": count,
            }
        )
        return timing

    def update(self, count, models, device, rng, fraction, settings):
        begin = time.monotonic()
        shape = self.actions[:count].shape
        with torch.inference_mode():
            values = []
            for observations in (self.obs[:count], self.next_obs[:count]):
                flat = torch.as_tensor(observations.reshape(-1, OBSERVATION_SIZE), device=device)
                values.append(
                    torch.cat([models["critic"](chunk).flatten() for chunk in flat.split(8192)])
                    .cpu()
                    .numpy()
                    .reshape(shape)
                )
        critic_seconds = time.monotonic() - begin
        begin = time.monotonic()
        report = update_ppo(
            models["actor"],
            models["critic"],
            models["actor_optimizer"],
            models["critic_optimizer"],
            (
                self.obs[:count],
                self.actions[:count],
                self.logs[:count],
                values[0],
                self.rewards[:count],
                values[1],
                self.terminal[:count],
                self.ended[:count],
                self.masks[:count],
                self.labels[:count],
            ),
            device,
            rng,
            fraction,
            teacher_enabled=False,
            rehearsal=models.get("rehearsal"),
            rehearsal_coefficient=settings.get("rehearsal_coefficient", 0.0),
            **{
                k: settings[k]
                for k in (
                    "learning_rate_start",
                    "learning_rate_end",
                    "entropy_start",
                    "entropy_end",
                )
            },
        )
        report.update({"critic_seconds": critic_seconds, "ppo_seconds": time.monotonic() - begin})
        return report
