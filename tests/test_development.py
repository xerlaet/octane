"""Correctness gates for the isolated playable-bot development track."""

import copy
import json

import numpy as np
import pytest
import torch

from octane.development import gae, make_actor, update_ppo
from octane.development_env import COMPONENTS, DevelopmentEnv, DevelopmentReward
from octane.environment import build_env
from octane.observations import (
    ACTION_SHA256,
    ACTIONS,
    OBSERVATION_SIZE,
    OBSERVATION_VERSION,
    encode,
)
from octane.policy import SavedPolicy


def test_relative_encoder_team_rotation_and_history():
    env = build_env()
    try:
        env.reset()
        state = env.state
        agent = next(iter(state.cars))
        previous = ACTIONS[17]
        original = encode(agent, state, previous)
        mirrored = copy.deepcopy(state)
        mirrored.ball = state.ball.inverted()
        mirrored.boost_pad_timers = state.boost_pad_timers[::-1].copy()
        for key, car in mirrored.cars.items():
            car.team_num = 1 - car.team_num
            car.physics = state.cars[key].physics.inverted()
        np.testing.assert_allclose(original, encode(agent, mirrored, previous), atol=1e-6)
        np.testing.assert_array_equal(original[-8:], previous)
        assert original.shape == (OBSERVATION_SIZE,)
    finally:
        env.close()


def test_gae_terminal_timeout_and_separate_trajectories():
    rewards = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    values = np.zeros_like(rewards)
    next_values = np.ones_like(rewards) * 10
    terminals = np.array([[1, 0], [0, 0]], dtype=np.float32)
    ended = np.array([[1, 1], [0, 0]], dtype=np.float32)
    adv, returns = gae(rewards, values, next_values, terminals, ended, gamma=0.9, lam=1)
    np.testing.assert_allclose(adv[0], [1, 11])
    np.testing.assert_allclose(adv[1], [12, 13])
    np.testing.assert_array_equal(returns, adv)


def test_reward_contact_direction_and_boost_no_stationary_farming():
    env = DevelopmentEnv(2026)
    try:
        state = env.env.state
        agents = env.agents
        reward = DevelopmentReward()
        reward.stage = 1
        reward.reset(agents, state, {})
        for c in state.cars.values():
            c.ball_touches = 0
        done = dict.fromkeys(agents, False)
        reward.get_rewards(agents, state, done, done, {})
        assert set(reward.components[agents[0]]) == set(COMPONENTS)
        for parts in reward.components.values():
            assert parts["touch"] == 0
            assert parts["impulse"] == 0
            assert parts["boost"] == 0
        blue = next(a for a in agents if state.cars[a].team_num == 0)
        state.cars[blue].ball_touches = 1
        reward.previous_ball_velocity = np.array([0, -1000, 0])
        state.ball.linear_velocity = np.array([0, 1000, 0])
        reward.get_rewards(agents, state, done, done, {})
        assert reward.components[blue]["impulse"] > 0
        reward.previous_ball_velocity = np.array([0, 1000, 0])
        state.ball.linear_velocity = np.array([0, -1000, 0])
        reward.get_rewards(agents, state, done, done, {})
        assert reward.components[blue]["impulse"] < 0
    finally:
        env.close()


def test_real_development_rollout_and_stage_reset():
    env = DevelopmentEnv(2026)
    try:
        contacts = 0
        for _ in range(300):
            result = env.step(env.teachers(), 2)
            assert np.isfinite(result[0]).all()
            assert np.isfinite(result[2]).all()
            contacts += result[6].sum()
        assert contacts > 0
        env.reset(2)
        assert env.reward.stage == env.start.stage == 2
        np.testing.assert_array_equal(env.observations()[:, -8:], 0)
    finally:
        env.close()


def test_checkpoint_logits_match_shared_loader_and_validate_version(tmp_path):
    actor = make_actor()
    checkpoint = tmp_path / "checkpoints" / "1"
    checkpoint.mkdir(parents=True)
    config = {
        "hidden_sizes": [512, 512, 256],
        "observation_version": OBSERVATION_VERSION,
        "observation_size": OBSERVATION_SIZE,
        "action_sha256": ACTION_SHA256,
    }
    (tmp_path / "metadata.json").write_text(json.dumps({"config": config}))
    torch.save(actor.state_dict(), checkpoint / "PPO_POLICY.pt")
    loaded = SavedPolicy(checkpoint)
    x = torch.randn(3, OBSERVATION_SIZE)
    np.testing.assert_allclose(
        loaded.model.get_output(x).detach().numpy(),
        actor(x).softmax(-1).detach().numpy(),
        atol=1e-7,
    )
    config["action_sha256"] = "invalid"
    (tmp_path / "metadata.json").write_text(json.dumps({"config": config}))
    with pytest.raises(ValueError, match="action table"):
        SavedPolicy(checkpoint)


def test_ppo_has_real_optimizer_updates_and_post_update_kl():
    from rlgym_ppo.ppo import ValueEstimator

    torch.set_num_threads(1)
    actor = make_actor()
    critic = ValueEstimator(OBSERVATION_SIZE, [512, 512, 256], "cpu")
    rng = np.random.default_rng(123)
    obs = rng.normal(size=(128, 4, OBSERVATION_SIZE)).astype(np.float32)
    acts = rng.integers(90, size=(128, 4))
    with torch.no_grad():
        old = (
            torch.distributions.Categorical(logits=actor(torch.from_numpy(obs)))
            .log_prob(torch.from_numpy(acts))
            .numpy()
        )
    zero = np.zeros((128, 4), dtype=np.float32)
    rewards = rng.normal(size=zero.shape).astype(np.float32)
    masks = np.ones_like(zero)
    masks[:, 1] = 0
    optimizer = torch.optim.Adam(actor.parameters(), lr=2e-4)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=2e-4)
    before = [p.detach().clone() for p in actor.parameters()]
    row = update_ppo(
        actor,
        critic,
        optimizer,
        critic_optimizer,
        (obs, acts, old, zero, rewards, zero, zero, zero, masks, acts),
        "cpu",
        rng,
        0.5,
    )
    assert row["optimizer_steps"] == 3
    assert row["train_transitions"] == 384
    assert row["post_update_kl"] > 0
    assert any(not torch.equal(p, q) for p, q in zip(before, actor.parameters(), strict=True))
