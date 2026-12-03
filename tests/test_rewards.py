import tomllib
from pathlib import Path

import numpy as np
import pytest
from rlgym.rocket_league.reward_functions import GoalReward, TouchReward

from octane.environment import build_env, build_training_env
from octane.rewards import StudyReward, shaping_values
from octane.train import check_resume, normalize_config

ROOT = Path(__file__).resolve().parents[1]


def test_pilot_configs_differ_only_in_rewards():
    simple = tomllib.loads((ROOT / "configs/simple.toml").read_text())
    shaped = tomllib.loads((ROOT / "configs/shaped.toml").read_text())
    assert simple.pop("rewards") != shaped.pop("rewards")
    assert normalize_config(simple) == normalize_config(shaped)


def test_simple_reward_matches_builtin_and_components_sum():
    env = build_env()
    try:
        env.reset()
        agents = env.agents
        state = env.state
        state.goal_scored = True
        state.ball.position = np.array([0, 5500, 100])
        done = dict.fromkeys(agents, True)
        info = {}
        reward = StudyReward()
        reward.reset(agents, state, info)
        actual = reward.get_rewards(agents, state, done, done, info)
        goals = GoalReward().get_rewards(agents, state, done, done, {})
        touches = TouchReward().get_rewards(agents, state, done, done, {})
        for agent in agents:
            assert actual[agent] == 10 * goals[agent] + 0.1 * touches[agent]
            assert actual[agent] == sum(
                v for k, v in info["reward_components"][agent].items() if k.endswith("_weighted")
            )
    finally:
        env.close()


def test_shaping_is_finite_at_zero_distance_and_team_relative():
    env = build_env()
    try:
        env.reset()
        state = env.state
        state.ball.position = np.array([0, 0, 100.0])
        state.ball.linear_velocity = np.array([0, 1000, 0.0])
        values = {}
        for agent, car in state.cars.items():
            car.physics.position = state.ball.position.copy()
            values[car.team_num] = shaping_values(agent, state)
            assert all(np.isfinite(v) for v in values[car.team_num].values())
        assert values[0]["ball_to_goal"] > 0
        assert values[1]["ball_to_goal"] < 0
    finally:
        env.close()


@pytest.mark.parametrize(
    "overrides",
    [
        {"batch_size": 0},
        {"minibatch_size": 3},
        {"seed": -1},
        {"hidden_sizes": []},
        {"rewards": {"typo": 1}},
        {"policy_lr": float("nan")},
    ],
)
def test_invalid_training_configs_fail_before_workers_start(overrides):
    config = tomllib.loads((ROOT / "configs/smoke.toml").read_text())
    with pytest.raises(ValueError):
        normalize_config({**config, **overrides})


def test_resume_rejects_reward_change(tmp_path):
    import json

    config = normalize_config(tomllib.loads((ROOT / "configs/smoke.toml").read_text()))
    checkpoint = tmp_path / "checkpoints" / "4096"
    checkpoint.mkdir(parents=True)
    (tmp_path / "metadata.json").write_text(json.dumps({"config": config}))
    (checkpoint / "BOOK_KEEPING_VARS.json").write_text(json.dumps({"cumulative_timesteps": 4096}))
    extended = {**config, "timesteps": 8192}
    check_resume(extended, checkpoint)
    with pytest.raises(ValueError, match="rewards"):
        check_resume({**extended, "rewards": {"goal": 1.0}}, checkpoint)


def test_worker_seed_controls_kickoff_sequence_and_team_diagnostics(tmp_path):
    import csv

    env = build_training_env(diagnostics_dir=tmp_path)
    try:
        sequences = []
        for _ in range(2):
            env.action_space.seed(123)
            sequence = []
            for _ in range(8):
                env.reset()
                sequence.append(tuple(env.rlgym_env.state.cars["blue-0"].physics.position))
            sequences.append(sequence)
        assert sequences[0] == sequences[1]
        assert len(set(sequences[0])) > 1
        env.step(np.array([[0], [0]]))
        env.flush()
        with next(tmp_path.glob("worker-*.csv")).open() as stream:
            row = next(csv.DictReader(stream))
        assert "blue_goal_raw" in row and "orange_goal_raw" in row
    finally:
        env.close()
