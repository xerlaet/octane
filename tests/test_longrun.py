"""Pool identity, recovery, guarded retention and task-deadline correctness."""

import json

import numpy as np
import pytest
import torch

from octane.development import make_actor
from octane.league import SnapshotLeague, anchor_manifest
from octane.retention import prune_recoveries


def constant_weights(action):
    actor = make_actor()
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.zero_()
        actor.model[6].bias[action] = 10
    return actor.state_dict()


def test_pool_routes_distinct_policies_and_preserves_active_retired_ids():
    league = SnapshotLeague("cpu", rolling_limit=1)
    a = league.add(constant_weights(7), "first", anchor=True)
    b = league.add(constant_weights(23), "second", anchor=True)
    c = league.add(constant_weights(51), "rolling")
    obs = np.zeros((4, 103), np.float32)
    np.testing.assert_array_equal(league.actions(obs, np.array([a, c, b, a])), [7, 51, 23, 7])
    d = league.add(constant_weights(52), "newer")
    league.prune([c])
    assert c in league.records and c not in league.eligible()
    assert set(league.eligible()) == {a, b, d}
    restored = SnapshotLeague("cpu")
    restored.load_state_dict(league.state_dict())
    np.testing.assert_array_equal(restored.actions(obs, np.array([a, c, b, d])), [7, 51, 23, 52])
    restored.prune()
    assert c not in restored.records


def test_pool_recovery_roundtrip(tmp_path):
    from octane.practice import models_for
    from octane.practice_runtime import CONTRACT, load_models, save_recovery

    torch.set_num_threads(1)
    models = models_for("cpu")
    models["league"] = SnapshotLeague("cpu")
    models["league"].add(constant_weights(17), "anchor", anchor=True)
    (tmp_path / "metadata.json").write_text(json.dumps({"config": CONTRACT}))
    path = save_recovery(
        tmp_path, "first", models, {"stage": 2}, {"test": 1}, np.random.default_rng(7)
    )
    anchors = anchor_manifest([], source=path)
    assert len(anchors) == 1 and anchors[0]["checkpoint"] == str(path)
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps(anchors[0]))
    assert len(anchor_manifest([selection], source=path)) == 1
    restored = models_for("cpu")
    restored["league"] = SnapshotLeague("cpu")
    load_models(path, restored, resume=True, expected_settings={"test": 1})
    np.testing.assert_array_equal(
        restored["league"].actions(np.zeros((2, 103), np.float32), np.zeros(2, dtype=int)), [17, 17]
    )


def test_retention_protects_baseline_validation_latest_and_foreign_files(tmp_path):
    (tmp_path / "metadata.json").write_text(json.dumps({"retention_managed": True}))
    parent = tmp_path / "checkpoints"
    parent.mkdir()
    paths = {}
    for i in range(1, 11):
        path = parent / f"{i * 100}-recovery-{i}"
        path.mkdir()
        paths[i] = path
        (path / "progress.json").write_text(json.dumps({"recovery_sequence": i}))
        (path / "manifest.json").write_text("{}")
    for name in ["0-baseline-1", "500-validation-2", "notes"]:
        (parent / name).mkdir()
    (tmp_path / "latest.json").write_text(json.dumps({"checkpoint": str(paths[8])}))
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_text("evidence")
    (parent / "999-recovery-999").symlink_to(outside, target_is_directory=True)
    prune_recoveries(tmp_path, 2, 3, [paths[2]])
    assert {i for i, path in paths.items() if path.exists()} == {2, 3, 6, 8, 9, 10}
    assert (outside / "keep").read_text() == "evidence"
    assert all((parent / name).exists() for name in ["0-baseline-1", "500-validation-2", "notes"])
    (tmp_path / "metadata.json").write_text("{}")
    with pytest.raises(ValueError, match="managed"):
        prune_recoveries(tmp_path)


def test_interception_deadline_is_terminal_without_false_goal_or_ground_contact():
    pytest.importorskip("octane._native")
    from octane.interceptions import WINDOW_STEPS
    from octane.native_env import NativeEnvPool
    from octane.observations import ACTIONS

    pool = NativeEnvPool(2, 9501, threads=2, start_profile="low_intercept_v1")
    pool.reset_all(2)
    neutral = int(np.flatnonzero(np.all(ACTIONS == 0, axis=1))[0])
    try:
        assert pool.interception_workers.tolist() == [True, False]
        for step in range(WINDOW_STEPS):
            result = pool.step_batch(np.full(4, neutral), 2)
            assert bool(result.terminal[0]) == (step == WINDOW_STEPS - 1)
            assert not result.goals[:2].any()
            assert not result.airborne_contacts[:2].any()
            assert result.terminal_observations[0, 23] > 0  # Ball local height remains above car.
        assert result.ended[0]
        np.testing.assert_array_equal(result.observations[:2, -8:], 0)
    finally:
        pool.close()


def test_interception_stays_airborne_for_the_whole_window():
    import copy

    from octane.development_env import DevelopmentEnv
    from octane.interceptions import WINDOW_STEPS, interception_start

    env = DevelopmentEnv(9502)
    try:
        for seed in range(20):
            np.random.seed(seed)
            state = copy.deepcopy(env.env.state)
            interception_start(state, 1)
            z = (
                state.ball.position[2]
                + state.ball.linear_velocity[2] * (WINDOW_STEPS / 15)
                - 325 * (WINDOW_STEPS / 15) ** 2
            )
            assert z > 180
    finally:
        env.close()


def test_low_interception_can_be_solved_by_legal_jump_controls():
    from octane.development_env import DevelopmentEnv
    from octane.interceptions import WINDOW_STEPS, interception_start
    from octane.observations import ACTIONS

    for seed in [0, 2, 7]:
        env = DevelopmentEnv(seed)
        try:
            env.reset(2)
            state = env.env.state
            np.random.seed(seed)
            interception_start(state, 1)
            env.env.set_state(state)
            env.reward.reset(env.agents, env.env.state, {})
            hit = False
            for step in range(WINDOW_STEPS):
                control = np.array([1, 0, 0, 0, 0, int(step < 4), 1, 0])
                action = int(np.flatnonzero(np.all(ACTIONS == control, axis=1))[0])
                env.env.step({env.agents[0]: np.array([action]), env.agents[1]: np.array([0])})
                state = env.env.state
                car = state.cars[env.agents[0]]
                hit = hit or (
                    car.ball_touches > 0
                    and car.physics.position[2] > 70
                    and state.ball.position[2] > 180
                )
            assert hit
        finally:
            env.close()


def test_low_task_python_native_reward_and_terminal_parity():
    pytest.importorskip("octane._native")
    from octane.development_env import DevelopmentEnv
    from octane.interceptions import WINDOW_STEPS
    from octane.native_env import NativeEnvPool
    from octane.observations import ACTIONS

    python = DevelopmentEnv(9541, start_profile="low_intercept_v1")
    native = NativeEnvPool(1, 9542, threads=1, start_profile="low_intercept_v1")
    try:
        python.reset(2)
        native.reset(0, 2, state=python.env.state)
        neutral = int(np.flatnonzero(np.all(ACTIONS == 0, axis=1))[0])
        for step in range(WINDOW_STEPS):
            actions = np.array([neutral, neutral])
            expected = python.step(actions, 2)
            actual = native.step(actions, 2)[0]
            assert actual[3:5] == expected[3:5]
            assert actual[3] == (step == WINDOW_STEPS - 1)
            for index in (2, 5, 6, 7, 8, 9, 10):
                np.testing.assert_allclose(actual[index], expected[index], atol=3e-5, rtol=2e-5)
    finally:
        python.close()
        native.close()


@pytest.mark.parametrize("profile", ["jump_shot_v1", "jump_shot_varied_v1"])
def test_goal_aligned_jump_task_python_native_physics_rewards_and_goal_parity(profile):
    pytest.importorskip("octane._native")
    from octane.development_env import DevelopmentEnv
    from octane.interceptions import JUMP_SHOT_STEPS
    from octane.jump_bootstrap import expert_action
    from octane.native_env import NativeEnvPool
    from octane.observations import ACTIONS

    python = DevelopmentEnv(101107, start_profile=profile)
    native = NativeEnvPool(1, 101108, threads=1, start_profile=profile)
    try:
        python.reset(2)
        assert python.start.hard_deadline and python.start.episode_steps == JUMP_SHOT_STEPS
        team = python.start.attacking_team
        native.reset(0, 2, state=python.env.state)
        neutral = int(np.flatnonzero(np.all(ACTIONS == 0, axis=1))[0])
        hit = False
        for step in range(JUMP_SHOT_STEPS):
            actions = np.full(2, neutral)
            actions[team] = expert_action(step)
            expected = python.step(actions, 2)
            actual = native.step(actions, 2)[0]
            assert actual[3:5] == expected[3:5]
            for index in (2, 5, 6, 7, 8, 9, 10):
                np.testing.assert_allclose(actual[index], expected[index], atol=3e-5, rtol=2e-5)
            hit = hit or bool(actual[10][team])
            if actual[4]:
                assert actual[3]
                break
        assert hit
    finally:
        python.close()
        native.close()


def test_ground_rehearsal_mask_uses_world_ball_height_for_both_teams_and_rotations():
    from octane.development_env import DevelopmentEnv
    from octane.jump_bootstrap import low_ball
    from octane.observations import encode

    env = DevelopmentEnv(104107)
    try:
        state = env.env.state
        for agent in env.agents:
            car = state.cars[agent]
            for angles in [(0, 0, 0), (0.7, -1.1, 0.8), (-0.4, 2.2, -2.4)]:
                car.physics.euler_angles = np.array(angles, np.float32)
                for height in [100, 300]:
                    state.ball.position = np.array([400, 800, height], np.float32)
                    assert bool(low_ball(encode(agent, state)[None])[0]) == (height < 180)
    finally:
        env.close()


def test_configured_drill_fraction_changes_arena_count_without_observation_contract():
    pytest.importorskip("octane._native")
    from octane.development import make_pool

    pool = make_pool(64, 106111, "native", 2, start_profile="jump_shot_v1", drill_fraction=0.03125)
    try:
        assert pool.interception_workers.sum() == 2
        assert pool.interception_mask.sum() == 4
        assert pool.observations.shape == (128, 103)
    finally:
        pool.close()
