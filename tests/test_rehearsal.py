"""Rehearsal must learn source probabilities without changing the disabled path."""

import hashlib

import numpy as np
import pytest
import torch

from octane.development import update_ppo
from octane.practice import load_rehearsal, models_for


def test_rehearsal_reduces_reference_kl_when_ppo_advantage_is_zero():
    torch.set_num_threads(1)
    torch.manual_seed(126101)
    rng = np.random.default_rng(126101)
    models = models_for("cpu")
    actor = models["actor"]
    observations = rng.normal(size=(16, 32, 103)).astype(np.float32)
    actions = np.zeros((16, 32), dtype=np.int64)
    zero = np.zeros_like(actions, dtype=np.float32)
    with torch.no_grad():
        logs = (
            torch.distributions.Categorical(logits=actor(torch.from_numpy(observations)))
            .log_prob(torch.from_numpy(actions))
            .numpy()
        )
    replay_obs = torch.from_numpy(observations.reshape(-1, 103))
    probabilities = torch.full((512, 90), 0.1 / 89)
    probabilities[:, 0] = 0.9

    def divergence():
        with torch.no_grad():
            return float(
                torch.nn.functional.kl_div(
                    actor(replay_obs).log_softmax(-1), probabilities, reduction="batchmean"
                )
            )

    before = divergence()
    report = update_ppo(
        actor,
        models["critic"],
        models["actor_optimizer"],
        models["critic_optimizer"],
        (observations, actions, logs, zero, zero, zero, zero, zero, np.ones_like(zero), actions),
        "cpu",
        rng,
        0,
        learning_rate_start=0.001,
        learning_rate_end=0.001,
        entropy_start=0,
        entropy_end=0,
        teacher_enabled=False,
        rehearsal=(replay_obs, probabilities),
        rehearsal_coefficient=1,
    )
    assert divergence() < before
    assert report["rehearsal_coefficient"] == 1
    assert np.isfinite(report["rehearsal_kl"])
    assert not probabilities.requires_grad


def test_rehearsal_load_checks_content_and_hash(tmp_path):
    path = tmp_path / "reference.npz"
    np.savez(
        path,
        observations=np.zeros((2, 103), np.float32),
        probabilities=np.full((2, 90), 1 / 90, np.float32),
    )
    settings = {
        "rehearsal_data": str(path),
        "rehearsal_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    models = {}
    load_rehearsal(models, settings, "cpu")
    assert models["rehearsal"][0].shape == (2, 103)
    settings["rehearsal_sha256"] = "wrong"
    with pytest.raises(ValueError, match="checksum"):
        load_rehearsal({}, settings, "cpu")
    np.savez(path, observations=np.zeros((2, 103)), probabilities=np.ones((2, 90)))
    settings["rehearsal_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="contract"):
        load_rehearsal({}, settings, "cpu")
