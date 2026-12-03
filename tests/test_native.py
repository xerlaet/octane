"""Native correctness gates against the preserved Python simulator/reward path."""

import copy

import numpy as np
import pytest

pytest.importorskip(
    "octane._native", reason="Build the optional native collector to run parity gates"
)

from octane.development_env import DevelopmentEnv, DevelopmentReward  # noqa: E402
from octane.native_env import NativeEnvPool, pack_state  # noqa: E402
from octane.observations import ACTIONS, encode  # noqa: E402
from octane.opponents import BallChaser  # noqa: E402


@pytest.fixture
def pair():
    seed = 73102
    native = NativeEnvPool(1, seed, threads=1)
    python = DevelopmentEnv(int(np.random.SeedSequence(seed).generate_state(1)[0]))
    try:
        yield native, python
    finally:
        native.close()
        python.close()


def load_state(native, python, state, stage):
    python.stage = python.reward.stage = python.start.stage = stage
    python.env.set_state(state)
    python.age = 0
    python.previous = {a: np.zeros(8) for a in python.agents}
    for cond in (python.env.termination_cond, python.env.truncation_cond, python.reward):
        cond.reset(python.agents, python.env.state, {})
    native.reset(0, stage, state=state)


def assert_outputs(actual, expected, *, reset=True):
    assert actual[3:5] == expected[3:5]
    for j in (0, 1, 2, 5, 6, 7, 8):
        if not reset and j in (0, 1):
            continue
        np.testing.assert_allclose(actual[j], expected[j], atol=3e-5, rtol=2e-5)


@pytest.mark.parametrize("stage", [0, 1, 2])
def test_native_same_state_transitions_and_curriculum_parity(pair, stage):
    native, python = pair
    native.reset(0, stage)
    python.reset(stage)
    np.testing.assert_allclose(native.observations, python.observations(), atol=2e-7)
    contacts = 0
    for _ in range(300):
        # Compare one action interval from identical states; collision trajectories
        # from independent compiler builds are not bit-for-bit reproducible.
        load_state(native, python, copy.deepcopy(python.env.state), stage)
        actions = python.teachers()
        expected = python.step(actions, stage)
        actual = native.step(actions, stage)[0]
        assert_outputs(actual, expected)
        contacts += actual[6].sum()
    assert contacts > 0


def test_all_actions_one_interval_and_input_delay_parity(pair):
    native, python = pair
    original = copy.deepcopy(python.env.state)
    original.boost_pad_timers = np.linspace(0, 3.3, 34, dtype=np.float32)
    for action in range(90):
        load_state(native, python, original, 1)
        controls = np.array([action, 89 - action])
        assert_outputs(native.step(controls, 1)[0], python.step(controls, 1))


@pytest.mark.parametrize("scenario", ["jump", "demo", "goal_blue", "goal_orange", "airborne"])
def test_special_state_observation_reward_and_terminal_parity(pair, scenario):
    native, python = pair
    state = copy.deepcopy(python.env.state)
    car = next(iter(state.cars.values()))
    if scenario == "demo":
        car.demo_respawn_timer = 2
    elif scenario == "jump":
        car.has_jumped = car.is_holding_jump = car.is_jumping = True
        car.jump_time = 0.08
        car.physics.position[2] = 80
        car.on_ground = False
    elif scenario == "airborne":
        car.physics.position[2] = 350
        car.physics.euler_angles = np.array([0.3, -0.4, 0.2])
        car.physics.angular_velocity = np.array([1, -2, 3], dtype=np.float32)
        car.physics.linear_velocity = np.array([100, 200, -300], dtype=np.float32)
        car.has_flipped = True
        car.flip_time = 0.2
        car.flip_torque = np.array([0.3, 0.4, 0], dtype=np.float32)
        car.on_ground = False
    else:
        sign = 1 if scenario == "goal_blue" else -1
        state.ball.position = np.array([0, sign * 5190, 150], dtype=np.float32)
        state.ball.linear_velocity = np.array([0, sign * 1500, 0], dtype=np.float32)
    state.boost_pad_timers = np.arange(34, dtype=np.float32) / 10
    load_state(native, python, state, 2)
    np.testing.assert_allclose(native.observations, python.observations(), atol=2e-7)
    actual = native.step(np.array([17, 32]), 2)[0]
    expected = python.step(np.array([17, 32]), 2)
    # Injecting goals changes reset counts; compare pre-reset terminal state.
    assert_outputs(actual, expected, reset=not scenario.startswith("goal"))
    if scenario.startswith("goal"):
        assert actual[3] and actual[4]
        np.testing.assert_array_equal(actual[0][:, -8:], 0)
        np.testing.assert_array_equal(actual[5][:, -8:], ACTIONS[[17, 32]])
        assert sorted(actual[8][:, 0]) == [-10, 10]


def test_no_touch_timeout_preserves_terminal_observation_and_changes_stage(pair):
    native, python = pair
    state = copy.deepcopy(python.env.state)
    state.ball.position = np.array([0, 0, 93.15], dtype=np.float32)
    for i, c in enumerate(state.cars.values()):
        c.physics.position = np.array([3000, (-1) ** i * 4000, 17], dtype=np.float32)
        c.physics.linear_velocity = np.zeros(3, dtype=np.float32)
        c.physics.angular_velocity = np.zeros(3, dtype=np.float32)
    load_state(native, python, state, 0)
    neutral = int(np.flatnonzero(np.all(ACTIONS == 0, axis=1))[0])
    for step in range(450):
        actual = native.step(np.array([neutral, neutral]), 2)[0]
        expected = python.step(np.array([neutral, neutral]), 2)
        assert_outputs(actual, expected)
        assert actual[4] == (step == 449)
    assert not actual[3]  # Timeout bootstraps; goal does not.
    assert not np.array_equal(actual[0], actual[5])
    assert python.stage == 2


def test_native_features_rewards_and_teacher_against_independent_python_view():
    pool = NativeEnvPool(4, 73103, threads=2)
    teacher = BallChaser()
    rewards = [DevelopmentReward() for _ in range(4)]
    try:
        for i in range(4):
            state = pool.state(i)
            rewards[i].reset(list(state.cars), state, {})
        rng = np.random.default_rng(73103)
        retained = pool.observations.copy()
        old = pool.observations
        for step in range(100):
            actions = rng.integers(90, size=8)
            outputs = pool.step(actions, 0)
            for i, out in enumerate(outputs):
                assert not out[4]
                state = pool.state(i)
                agents = list(state.cars)
                obs = np.stack(
                    [encode(a, state, ACTIONS[actions[2 * i + j]]) for j, a in enumerate(agents)]
                )
                np.testing.assert_allclose(out[0], obs, atol=2e-6)
                np.testing.assert_array_equal(
                    out[1], [teacher.action(a, state, None)[0] for a in agents]
                )
                reference = rewards[i].get_rewards(agents, state, {}, {}, {})
                np.testing.assert_allclose(out[2], list(reference.values()), atol=1e-6)
        np.testing.assert_array_equal(old, retained)  # No aliasing into next step.
    finally:
        pool.close()


def test_native_input_validation_and_seed_reproducibility():
    first, second = NativeEnvPool(2, 73104, threads=1), NativeEnvPool(2, 73104, threads=2)
    try:
        for _ in range(10):
            np.testing.assert_array_equal(first.observations, second.observations)
            first.step(first.teachers, 0)
            second.step(second.teachers, 0)
        for actions in (np.array([-1, 0, 0, 0]), np.array([90, 0, 0, 0]), np.zeros(2, dtype=int)):
            with pytest.raises(ValueError):
                first.step(actions, 0)
        with pytest.raises(ValueError):
            first.step(np.zeros(4, dtype=int), 3)
        ball, cars, pads = pack_state(first.state(0))
        ball[0] = np.nan
        with pytest.raises(ValueError, match="Nonfinite"):
            first.native.reset(0, ball, cars, pads, 0)
    finally:
        first.close()
        second.close()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_native_rollout_gae_ppo_and_shared_checkpoint_loader(tmp_path, device):
    import json

    import torch
    from rlgym_ppo.ppo import ValueEstimator

    from octane.development import gae, inference, make_actor, save_checkpoint, update_ppo
    from octane.observations import ACTION_SHA256, OBSERVATION_SIZE, OBSERVATION_VERSION
    from octane.policy import SavedPolicy

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not visible in this execution context")
    torch.set_num_threads(1)
    torch.manual_seed(73105)
    pool = NativeEnvPool(4, 73105, threads=2)
    actor = make_actor(device)
    critic = ValueEstimator(OBSERVATION_SIZE, [512, 512, 256], device).to(device)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=2e-4)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=2e-4)
    before = [p.detach().clone() for p in actor.parameters()]
    obs, actions, logs, rewards, next_obs, terminal, ended, labels = ([] for _ in range(8))
    try:
        for _ in range(64):
            obs.append(pool.observations.copy())
            labels.append(pool.teachers.copy())
            a, log = inference(actor, pool.observations, device, sample=True)
            result = pool.step(a, 0)
            actions.append(a)
            logs.append(log)
            rewards.append(np.concatenate([o[2] for o in result]))
            next_obs.append(np.concatenate([o[5] for o in result]))
            terminal.append(np.repeat([o[3] for o in result], 2))
            ended.append(np.repeat([o[4] for o in result], 2))
        obs, actions, logs, rewards, next_obs, terminal, ended, labels = (
            np.asarray(x) for x in (obs, actions, logs, rewards, next_obs, terminal, ended, labels)
        )
        with torch.no_grad():
            values = (
                critic(torch.from_numpy(obs.reshape(-1, OBSERVATION_SIZE)).to(device))
                .cpu()
                .numpy()
                .reshape(64, 8)
            )
            next_values = (
                critic(torch.from_numpy(next_obs.reshape(-1, OBSERVATION_SIZE)).to(device))
                .cpu()
                .numpy()
                .reshape(64, 8)
            )
        # Exercise the same terminal/timeout-aware GAE used by update_ppo.
        advantages, returns = gae(rewards, values, next_values, terminal, ended)
        assert np.isfinite(advantages).all() and np.isfinite(returns).all()
        row = update_ppo(
            actor,
            critic,
            actor_optimizer,
            critic_optimizer,
            (
                obs,
                actions,
                logs,
                values,
                rewards,
                next_values,
                terminal,
                ended,
                np.ones_like(rewards),
                labels,
            ),
            device,
            np.random.default_rng(73105),
            0.5,
        )
        assert row["optimizer_steps"] > 0
        assert row["post_update_kl"] > 0
        assert row["train_transitions"] == 512
        assert any(not torch.equal(a, b) for a, b in zip(before, actor.parameters(), strict=True))
        config = {
            "hidden_sizes": [512, 512, 256],
            "observation_version": OBSERVATION_VERSION,
            "observation_size": OBSERVATION_SIZE,
            "action_sha256": ACTION_SHA256,
        }
        (tmp_path / "metadata.json").write_text(json.dumps({"config": config}))
        checkpoint = save_checkpoint(
            tmp_path,
            "native-smoke",
            actor,
            critic,
            actor_optimizer,
            critic_optimizer,
            {"transitions": 512},
        )
        loaded = SavedPolicy(checkpoint)
        x = torch.from_numpy(pool.observations)
        np.testing.assert_allclose(
            loaded.model.get_output(x).detach().numpy(),
            actor(x.to(device)).softmax(-1).detach().cpu().numpy(),
            atol=1e-7,
        )
    finally:
        pool.close()
