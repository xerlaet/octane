"""Recovery integrity, actual training, batched boundaries and selection rules."""

import json

import numpy as np
import pytest
import torch

from octane.collection import StepBatch
from octane.development import schedule, selection_score
from octane.practice import complete_selection, evaluate_preserving_rng, models_for
from octane.practice_runtime import (
    CONTRACT,
    Rollout,
    load_models,
    random_state,
    restore_random_state,
    save_recovery,
    verified_recovery,
)


@pytest.fixture
def recovery(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(8123)
    models = models_for("cpu")
    models["frozen"].load_state_dict(models["actor"].state_dict())
    # Populate Adam's moving moments so restoration checks more than weights.
    for network, optimizer in (("actor", "actor_optimizer"), ("critic", "critic_optimizer")):
        loss = models[network](torch.randn(4, 103)).square().mean()
        models[optimizer].zero_grad()
        loss.backward()
        models[optimizer].step()
    (tmp_path / "metadata.json").write_text(json.dumps({"config": CONTRACT}))
    settings = {"test": 1}
    progress = {"transitions": 512, "stage": 2, "training_seconds": 1.5}
    rng = np.random.default_rng(8123)
    checkpoint = save_recovery(tmp_path, "first", models, progress, settings, rng)
    return tmp_path, checkpoint, models, settings, progress, rng


def test_recovery_restores_weights_optimizer_frozen_progress_and_rng(recovery):
    root, checkpoint, models, settings, progress, rng = recovery
    expected = rng.normal(size=8)
    expected_torch = torch.randn(8)
    restored_models = models_for("cpu")
    payload = load_models(checkpoint, restored_models, resume=True, expected_settings=settings)
    assert payload["progress"] == progress
    for key in ("actor", "critic", "frozen"):
        for a, b in zip(models[key].parameters(), restored_models[key].parameters(), strict=True):
            assert torch.equal(a, b)
    for key in ("actor_optimizer", "critic_optimizer"):
        original = models[key].state_dict()
        restored = restored_models[key].state_dict()
        assert restored["param_groups"] == original["param_groups"]
        for index, values in original["state"].items():
            for name, value in values.items():
                assert torch.equal(value, restored["state"][index][name])
    restore_random_state(payload["random"], rng)
    np.testing.assert_array_equal(rng.normal(size=8), expected)
    assert torch.equal(torch.randn(8), expected_torch)
    assert json.loads((root / "latest.json").read_text())["checkpoint"] == str(checkpoint)


def test_initialize_resets_optimizer_and_checks_resume_compatibility(recovery):
    _, checkpoint, _, settings, _, _ = recovery
    initialized = models_for("cpu")
    assert load_models(checkpoint, initialized) is None
    assert not initialized["actor_optimizer"].state
    with pytest.raises(ValueError, match="Resume settings"):
        load_models(checkpoint, initialized, resume=True, expected_settings={**settings, "test": 2})


def test_atomic_failure_keeps_previous_checkpoint_and_pointer(recovery, monkeypatch):
    root, checkpoint, models, settings, progress, rng = recovery
    pointer = (root / "latest.json").read_bytes()

    def fail(*args, **kwargs):
        raise OSError("simulated interrupted write")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="interrupted"):
        save_recovery(root, "broken", models, progress, settings, rng)
    assert (root / "latest.json").read_bytes() == pointer
    assert not (root / "checkpoints" / "broken").exists()
    assert len(list((root / "checkpoints").iterdir())) == 1
    assert verified_recovery(checkpoint)["progress"] == progress


def test_recovery_detects_corruption(recovery):
    _, checkpoint, _, _, _, _ = recovery
    with (checkpoint / "recovery.pt").open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(ValueError, match="checksum"):
        verified_recovery(checkpoint)


def test_partial_or_wrong_schedule_cannot_select():
    entries = schedule(8123, 2026120190, 2)
    result = {
        "summary": {"win_rate": 1.0, "average_goal_difference": 10},
        "matches": entries,
        "complete": True,
    }
    assert complete_selection(result, entries)[0] == 1
    result["complete"] = False
    assert selection_score(result)[0] == -1
    with pytest.raises(ValueError, match="Incomplete"):
        complete_selection(result, entries)
    result["complete"] = True
    result["matches"] = entries[::-1]
    with pytest.raises(ValueError, match="mismatched"):
        complete_selection(result, entries)


def test_evaluation_preserves_training_rng(monkeypatch):
    import octane.practice as practice

    rng = np.random.default_rng(8124)
    before = random_state(rng)

    def fake(*args, **kwargs):
        np.random.seed(12)
        torch.manual_seed(12)
        rng.normal(size=5)
        raise RuntimeError("evaluation failed")

    monkeypatch.setattr(practice, "evaluate", fake)
    with pytest.raises(RuntimeError, match="evaluation failed"):
        evaluate_preserving_rng(None, None, [], 1, rng)
    actual = rng.normal(size=5), torch.randn(5)
    restore_random_state(before, rng)
    np.testing.assert_array_equal(actual[0], rng.normal(size=5))
    assert torch.equal(actual[1], torch.randn(5))


def test_native_batch_roundtrip_and_preallocated_learning():
    pytest.importorskip("octane._native")
    from octane.native_env import NativeEnvPool

    pool = NativeEnvPool(4, 8125, threads=2)
    pool.reset_all(2)
    models = models_for("cpu")
    models["frozen"].load_state_dict(models["actor"].state_dict())
    rng = np.random.default_rng(8125)
    before = [p.detach().clone() for p in models["actor"].parameters()]
    buffer = Rollout(64, 4)
    try:
        original = pool.step_batch(pool.teachers, 2)
        roundtrip = StepBatch.from_outputs(original.outputs())
        for name in original.__dataclass_fields__:
            np.testing.assert_array_equal(getattr(original, name), getattr(roundtrip, name))
        modes, teams = np.array([0, 1, 2, 0]), np.array([0, 1, 0, 1])
        info = buffer.collect(pool, models["actor"], models["frozen"], "cpu", rng, 2, modes, teams)
        settings = {
            "learning_rate_start": 7.5e-5,
            "learning_rate_end": 5e-5,
            "entropy_start": 0.0016,
            "entropy_end": 0.001,
        }
        report = buffer.update(info["steps"], models, "cpu", rng, 0.5, settings)
        assert info["joint_transitions"] == 512
        assert report["train_transitions"] == info["learner_transitions"]
        assert report["optimizer_steps"] > 0 and report["teacher_coefficient"] == 0
        assert any(
            not torch.equal(a, b) for a, b in zip(before, models["actor"].parameters(), strict=True)
        )
        # Masks match which cars actually received fixed-opponent actions.
        np.testing.assert_array_equal(buffer.masks[0], [1, 1, 0, 1, 1, 0, 1, 1])
        assert np.isfinite(buffer.next_obs).all()
        saved = pool.reset_rng_states()
        pool.restore_reset_rng_states(saved, 2)
        restored_obs = pool.observations.copy()
        pool.restore_reset_rng_states(saved, 2)
        np.testing.assert_array_equal(restored_obs, pool.observations)
    finally:
        pool.close()


def test_restored_adam_produces_identical_next_update(recovery):
    _, checkpoint, original, settings, _, _ = recovery
    restored = models_for("cpu")
    load_models(checkpoint, restored, resume=True, expected_settings=settings)
    x = torch.linspace(-1, 1, 103 * 8).reshape(8, 103)
    for network, optimizer in (("actor", "actor_optimizer"), ("critic", "critic_optimizer")):
        for models in (original, restored):
            models[optimizer].zero_grad()
            models[network](x).square().mean().backward()
            models[optimizer].step()
        for a, b in zip(
            original[network].parameters(), restored[network].parameters(), strict=True
        ):
            assert torch.equal(a, b)


def test_only_frozen_opponent_observations_are_inferred(monkeypatch):
    pytest.importorskip("octane._native")
    import octane.practice_runtime as runtime
    from octane.native_env import NativeEnvPool

    pool = NativeEnvPool(4, 8126, threads=2)
    models = models_for("cpu")
    models["frozen"].load_state_dict(models["actor"].state_dict())
    calls = []
    actual = runtime.inference

    def tracking(actor, obs, device, sample=False):
        calls.append((len(obs), sample))
        return actual(actor, obs, device, sample)

    monkeypatch.setattr(runtime, "inference", tracking)
    try:
        Rollout(1, 4).collect(
            pool,
            models["actor"],
            models["frozen"],
            "cpu",
            np.random.default_rng(8126),
            0,
            np.array([0, 1, 2, 0]),
            np.zeros(4, dtype=int),
        )
        assert calls == [(8, True), (1, False)]
    finally:
        pool.close()


def test_initialization_preserves_legacy_and_practice_schedule_rates():
    from octane.practice_runtime import initial_rates

    old = initial_rates({}, {"learning_rate": 6e-5, "entropy_coefficient": 0.0012})
    assert old == {"learning_rate_start": 6e-5, "entropy_start": 0.0012}
    newer = initial_rates(
        {
            "learning_rate_start": 7.5e-5,
            "learning_rate_end": 5e-5,
            "entropy_start": 0.0016,
            "entropy_end": 0.001,
            "decay_seconds": 1200,
        },
        {"training_seconds": 600},
    )
    assert newer["learning_rate_start"] == pytest.approx(6.25e-5)
    assert newer["entropy_start"] == pytest.approx(0.0013)


def test_jump_selection_guard_rejects_skill_loss_even_when_match_score_improves():
    entries = [{"opponent": "script", "match": 0, "seed": 1, "policy_team": 0}]
    result = {
        "complete": True,
        "matches": entries,
        "summary": {"win_rate": 1.0, "average_goal_difference": 10, "touches_per_minute": 20},
        "jump_validation": {
            "air": {
                "complete": True,
                "summary": {
                    "airborne_success_rate": 1.0,
                    "goals_after_airborne_contact": 16,
                    "trials": 16,
                },
            },
            "ground": {"complete": True, "summary": {"goals": 24}},
        },
    }
    assert complete_selection(result, entries, 24)[0] == 1
    result["jump_validation"]["air"]["summary"]["airborne_success_rate"] = 0
    assert complete_selection(result, entries, 24)[0] == -float("inf")
    result["jump_validation"]["air"]["summary"]["airborne_success_rate"] = 1
    result["jump_validation"]["ground"]["summary"]["goals"] = 22
    assert complete_selection(result, entries, 24)[0] == -float("inf")
    result["jump_validation"]["ground"]["complete"] = False
    with pytest.raises(ValueError, match="Incomplete jump"):
        complete_selection(result, entries, 24)


def test_varied_validation_requires_broader_contacts_and_breaks_match_ties():
    entries = [{"opponent": "script", "match": 0, "seed": 1, "policy_team": 0}]
    result = {
        "complete": True,
        "matches": entries,
        "summary": {"win_rate": 1.0, "average_goal_difference": 10, "touches_per_minute": 20},
        "jump_validation": {
            "air": {
                "complete": True,
                "summary": {
                    "airborne_success_rate": 1.0,
                    "goals_after_airborne_contact": 16,
                    "trials": 16,
                },
            },
            "ground": {"complete": True, "summary": {"goals": 24}},
            "varied_air": {
                "complete": True,
                "summary": {"airborne_success_rate": 0.5, "airborne_contacts": 8},
            },
        },
    }
    assert complete_selection(result, entries, 24) == (1.0, 8, 10, 20)
    result["jump_validation"]["varied_air"]["summary"]["airborne_success_rate"] = 0
    assert complete_selection(result, entries, 24) == (-float("inf"),) * 4
