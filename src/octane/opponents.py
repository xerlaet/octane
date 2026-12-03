"""Frozen scripted controller using the same discrete actions as the policy."""

import numpy as np
from rlgym.rocket_league.action_parsers import LookupTableAction


class BallChaser:
    """Drive toward the ball, steering in the car's local horizontal frame."""

    def __init__(self):
        self.lookup = LookupTableAction.make_lookup_table()

    def action(self, agent, state, observation):
        car = state.cars[agent]
        delta = state.ball.position[:2] - car.physics.position[:2]
        forward = car.physics.forward[:2]
        angle = np.arctan2(forward[0] * delta[1] - forward[1] * delta[0], np.dot(forward, delta))
        steer = int(np.sign(angle)) if abs(angle) > 0.1 else 0
        boost = int(abs(angle) < 0.15 and np.linalg.norm(delta) > 1200)
        control = np.array([1, steer, 0, steer, 0, 0, boost, 0])
        matches = np.flatnonzero(np.all(self.lookup == control, axis=1))
        return np.array([matches[0]], dtype=np.int64)
