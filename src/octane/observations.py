"""Versioned, game-portable 1v1 observations and action identity."""

import hashlib

import numpy as np
from rlgym.rocket_league.action_parsers import LookupTableAction

OBSERVATION_VERSION = "relative_v1"
OBSERVATION_SIZE = 103
ACTIONS = LookupTableAction.make_lookup_table().astype(np.float32)
ACTION_SHA256 = hashlib.sha256(ACTIONS.tobytes()).hexdigest()


def encode(agent, state, previous_action=None):
    """103 float32 inputs; relative vectors use the controlled car's axes.

    Layout: self 21, ball 13, opponent 15, goals 12, pads 34, previous action 8.
    Only quantities available through RLBot are used. No simulator-only rewards,
    contact counters, randomization labels, or future information enter the policy.
    """
    car = state.cars[agent]
    others = [c for key, c in state.cars.items() if key != agent]
    if len(others) != 1 or others[0].team_num == car.team_num:
        raise ValueError("relative_v1 requires standard 1v1")
    p, other, ball = car.physics, others[0], state.ball
    axes = p.rotation_mtx
    inv = np.array([-1, -1, 1]) if car.team_num else np.ones(3)
    delta = ball.position - p.position
    attack = 1 if car.team_num == 0 else -1
    goals = [np.array([0, attack * y, 321.0]) - p.position for y in (5120, -5120)]
    previous = np.zeros(8) if previous_action is None else np.asarray(previous_action)
    if previous.shape != (8,):
        raise ValueError("Expected eight previous controller inputs")
    result = np.concatenate(
        [
            p.position * inv / np.array([4096, 6000, 2044]),
            p.forward * inv,
            p.up * inv,
            p.linear_velocity @ axes / 2300,
            p.angular_velocity @ axes / 5.5,
            [
                car.boost_amount / 100,
                car.on_ground,
                car.has_flip,
                car.is_holding_jump,
                car.has_jumped,
                car.demo_respawn_timer / 3,
            ],
            delta @ axes / 2300,
            (ball.linear_velocity - p.linear_velocity) @ axes / 2300,
            ball.linear_velocity @ axes / 6000,
            ball.angular_velocity @ axes / 6,
            [np.linalg.norm(delta) / 6000],
            (other.physics.position - p.position) @ axes / 2300,
            (other.physics.linear_velocity - p.linear_velocity) @ axes / 2300,
            other.physics.forward @ axes,
            other.physics.up @ axes,
            [other.boost_amount / 100, other.on_ground, other.demo_respawn_timer / 3],
            *[g @ axes / 6000 for g in goals],
            *[g @ axes / max(np.linalg.norm(g), 1) for g in goals],
            (state.boost_pad_timers[::-1] if car.team_num else state.boost_pad_timers) / 10,
            previous,
        ]
    ).astype(np.float32)
    if result.shape != (OBSERVATION_SIZE,) or not np.isfinite(result).all():
        raise ValueError("Invalid relative_v1 observation")
    return result
