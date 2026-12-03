"""Configurable reward components with raw and weighted diagnostics."""

import numpy as np
from rlgym.api import RewardFunction
from rlgym.rocket_league import common_values
from rlgym.rocket_league.reward_functions import GoalReward, TouchReward

DEFAULT_WEIGHTS = {"goal": 10.0, "touch": 0.1}
SHAPING_TERMS = ("speed_toward_ball", "ball_to_goal", "defensive_position")


def shaping_values(agent, state):
    car = state.cars[agent]
    ball = state.ball
    delta = ball.position - car.physics.position
    distance = np.linalg.norm(delta)
    toward_ball = float(np.dot(car.physics.linear_velocity, delta / max(distance, 1e-6)))
    attack_y = common_values.BACK_NET_Y if car.team_num == 0 else -common_values.BACK_NET_Y
    toward_goal = np.array([0, attack_y, 0]) - ball.position
    velocity_to_goal = float(
        np.dot(ball.linear_velocity, toward_goal / max(np.linalg.norm(toward_goal), 1e-6))
    )
    # A ground defensive anchor halfway between ball and own goal, with bounded x.
    anchor = np.array(
        [
            np.clip(ball.position[0] * 0.5, -common_values.SIDE_WALL_X, common_values.SIDE_WALL_X),
            (ball.position[1] - attack_y) * 0.5,
        ]
    )
    defense_distance = np.linalg.norm(car.physics.position[:2] - anchor)
    return {
        "speed_toward_ball": float(np.clip(toward_ball / common_values.CAR_MAX_SPEED, 0, 1)),
        "ball_to_goal": float(np.clip(velocity_to_goal / common_values.BALL_MAX_SPEED, -1, 1)),
        "defensive_position": float(np.clip(1 - defense_distance / 4000, 0, 1)),
    }


class StudyReward(RewardFunction):
    def __init__(self, weights=None):
        self.weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
        unknown = set(self.weights) - {"goal", "touch", *SHAPING_TERMS}
        if unknown or not all(np.isfinite(w) for w in self.weights.values()):
            raise ValueError(f"Invalid reward weights/terms: {self.weights}")
        self.goal = GoalReward()
        self.touch = TouchReward()

    def reset(self, agents, initial_state, shared_info):
        self.goal.reset(agents, initial_state, shared_info)
        self.touch.reset(agents, initial_state, shared_info)
        shared_info["reward_components"] = {}

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        goals = self.goal.get_rewards(agents, state, is_terminated, is_truncated, shared_info)
        touches = self.touch.get_rewards(agents, state, is_terminated, is_truncated, shared_info)
        totals, diagnostics = {}, {}
        for agent in agents:
            raw = {"goal": goals[agent], "touch": touches[agent]}
            if set(self.weights) & set(SHAPING_TERMS):
                raw.update(shaping_values(agent, state))
            diagnostics[agent] = {
                **{name + "_raw": raw[name] for name in self.weights},
                **{name + "_weighted": raw[name] * w for name, w in self.weights.items()},
            }
            totals[agent] = sum(raw[name] * w for name, w in self.weights.items())
        shared_info["reward_components"] = diagnostics
        return totals
