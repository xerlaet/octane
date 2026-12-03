"""Goal-mouth geometry, useful saves, no free progress credit, and native parity."""

import copy

import numpy as np
import pytest

from octane.development_env import DevelopmentEnv, DevelopmentReward
from octane.shooting import contact_diagnostics, crossing, signed_quality


def test_ground_shots_wide_high_away_and_team_symmetry():
    p = np.array([0, 2500, 93.15], np.float32)
    good = crossing(p, [0, 1800, 0], 1)
    assert good[0] > 0 and good[1]
    assert crossing(p, [2000, 1800, 0], 1)[0] == 0
    assert crossing([0, 4800, 1000], [0, 1800, 1000], 1)[0] == 0
    assert crossing(p, [0, -1800, 0], 1)[0] == 0
    assert crossing(p, [0, 100, 0], 1)[0] == 0  # Beyond the six-second proxy horizon.
    np.testing.assert_allclose(good, crossing(p * np.array([-1, -1, 1]), [0, -1800, 0], -1))


def test_contact_improvement_save_own_goal_and_no_velocity_change():
    p = np.array([0, 2500, 93.15], np.float32)
    assert contact_diagnostics(p, [0, 0, 0], [0, 1800, 0], 1, True)[2] > 0
    np.testing.assert_array_equal(contact_diagnostics(p, [0, 1800, 0], [0, 1800, 0], 1, True)[2], 0)
    assert contact_diagnostics(p, [0, 0, 0], [0, 1800, 0], 1, False).sum() == 0
    assert contact_diagnostics([0, -4000, 93.15], [0, -1800, 0], [1000, 0, 0], 1, True)[2] > 0
    assert contact_diagnostics([0, -4000, 93.15], [0, 0, 0], [0, -1800, 0], 1, True)[2] < 0
    # Slowing an away-moving ball without creating a shot is not a shooting bonus.
    assert contact_diagnostics(p, [0, -1000, 0], [0, -500, 0], 1, True)[0] == 0


def test_native_geometry_matches_python_random_states():
    native = pytest.importorskip("octane._native")
    rng = np.random.default_rng(9301)
    for _ in range(300):
        p = rng.uniform([-3500, -5000, 91.25], [3500, 5000, 1500]).astype(np.float32)
        v = rng.uniform([-4000, -4000, -1500], [4000, 4000, 2500]).astype(np.float32)
        for attack in (-1, 1):
            np.testing.assert_allclose(
                native.crossing(p, v, attack), crossing(p, v, attack), atol=1e-9
            )
            assert -1 <= signed_quality(p, v, attack) <= 1


@pytest.mark.parametrize("stage", [0, 1, 2])
def test_new_reward_native_python_parity_and_default_preserved(stage):
    pytest.importorskip("octane._native")
    from octane.native_env import NativeEnvPool

    pool = NativeEnvPool(1, 9302, threads=1, reward_profile="goal_directed_v1")
    env = DevelopmentEnv(9302, reward_profile="goal_directed_v1")
    rng = np.random.default_rng(9302)
    try:
        env.reset(stage)
        for _ in range(100):
            # Reanchor each transition to avoid independent build collision drift.
            state = copy.deepcopy(env.env.state)
            pool.reset(0, stage, state)
            env.env.set_state(state)
            env.reward.reset(env.agents, env.env.state, {})
            env.age = 0
            env.previous = {a: np.zeros(8) for a in env.agents}
            actions = rng.integers(90, size=2)
            actual = pool.step_batch(actions, stage)
            expected = env.step(actions, stage)
            np.testing.assert_allclose(actual.rewards, expected[2], atol=3e-5)
            np.testing.assert_allclose(actual.components, expected[8], atol=3e-5)
            np.testing.assert_allclose(actual.shot_diagnostics, expected[9], atol=3e-5)
        assert env.reward.component_names[4] == "contact_quality"
        assert DevelopmentReward().component_names[4] == "impulse"
    finally:
        pool.close()
        env.close()


def test_shooting_starts_are_legal_varied_and_team_rotated():
    from octane.shooting import shooting_start

    env = DevelopmentEnv(9303)
    try:
        original = copy.deepcopy(env.env.state)
        for difficulty in range(3):
            blue, orange = copy.deepcopy(original), copy.deepcopy(original)
            np.random.seed(9304 + difficulty)
            shooting_start(blue, 1, difficulty=difficulty)
            np.random.seed(9304 + difficulty)
            shooting_start(orange, -1, difficulty=difficulty)
            invert = np.array([-1, -1, 1])
            np.testing.assert_allclose(blue.ball.position * invert, orange.ball.position, atol=1e-5)
            for c, d in zip(blue.cars.values(), reversed(list(orange.cars.values())), strict=True):
                np.testing.assert_allclose(
                    c.physics.position * invert, d.physics.position, atol=1e-4
                )
                np.testing.assert_allclose(c.physics.forward * invert, d.physics.forward, atol=1e-5)
                assert abs(c.physics.position[0]) < 3500 and abs(c.physics.position[1]) < 4500
                assert 0 <= c.boost_amount <= 100
    finally:
        env.close()


def test_shooting_suite_is_paired_and_repeatable():
    from octane.shooting_suite import schedule

    first = schedule(9305, 2026120195, 6)
    assert first == schedule(9305, 2026120195, 6)
    assert len(first) == 12
    assert set(r["difficulty"] for r in first) == {0, 1, 2}
    for a, b in zip(first[::2], first[1::2], strict=True):
        assert a["seed"] == b["seed"] and a["policy_team"] == 0 and b["policy_team"] == 1
