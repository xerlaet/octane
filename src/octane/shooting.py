"""Versioned goal-mouth contact proxy and reproducible ground shooting starts.

The proxy is a straight horizontal ray plus ballistic vertical floor bounces,
not a scoring probability: it ignores defenders, spin, drag, walls and ceilings.
"""

import math

import numpy as np

REWARD_PROFILES = ("development_v1", "goal_directed_v1")
START_PROFILES = (
    "development_v1",
    "shooting_v1",
    "low_intercept_v1",
    "jump_shot_v1",
    "jump_shot_varied_v1",
    "kickoff_v1",
)
SHOT_FIELDS = (
    "on_target_touches",
    "own_target_touches",
    "quality_gain",
    "on_target_speed",
    "wide_touches",
)
RADIUS = 91.25
GOAL_X = 892.755 - RADIUS
GOAL_Z = 642.775 - RADIUS


def crossing(position, velocity, attack):
    """Return (quality in [0,1], inside opening, forward speed)."""
    x, y, z = map(float, position)
    vx, vy, vz = map(float, velocity)
    speed = attack * vy
    if speed <= 1:
        return 0.0, False, 0.0
    time = max(0.0, 5120 - attack * y) / speed
    if time > 6:
        return 0.0, False, speed
    target_x = x + vx * time
    remaining = time
    z = max(z, RADIUS)
    for _ in range(8):
        hit_time = (vz + math.sqrt(vz * vz + 1300 * (z - RADIUS))) / 650
        if hit_time < 1e-6:
            z = RADIUS
            break
        if remaining <= hit_time:
            z += vz * remaining - 325 * remaining * remaining
            break
        remaining -= hit_time
        vz = -0.6 * (vz - 650 * hit_time)
        z = RADIUS
        if vz < 60:
            break
    horizontal = np.clip((GOAL_X + 350 - abs(target_x)) / 350, 0, 1)
    vertical = np.clip((GOAL_Z + 200 - z) / 200, 0, 1)
    quality = min(speed / 2300, 1) * horizontal * vertical / (1 + time / 3)
    on_target = abs(target_x) <= GOAL_X and z <= GOAL_Z
    return float(quality), bool(on_target), speed


def signed_quality(position, velocity, attack):
    return crossing(position, velocity, attack)[0] - crossing(position, velocity, -attack)[0]


def contact_diagnostics(position, before_velocity, after_velocity, attack, touched):
    after, on_target, speed = crossing(position, after_velocity, attack)
    own, own_target, _ = crossing(position, after_velocity, -attack)
    gain = (after - own) - signed_quality(position, before_velocity, attack)
    return np.array(
        [
            touched * on_target,
            touched * own_target,
            touched * gain,
            touched * on_target * speed,
            touched * (speed > 100 and not on_target),
        ],
        dtype=np.float32,
    )


def component_names(profile):
    from octane.development_env import COMPONENTS

    if profile not in REWARD_PROFILES:
        raise ValueError("Unknown reward profile")
    return tuple(
        "contact_quality" if name == "impulse" and profile == "goal_directed_v1" else name
        for name in COMPONENTS
    )


def shooting_start(state, attack, *, difficulty=None):
    """Varied ground shot; team orientation is explicit for mirrored evaluation.

    Easy straight shots, angled approaches and guarded shots occur equally.
    Opponent remains present; unguarded opponents start distant and stationary.
    """
    if difficulty is None:
        difficulty = int(np.random.randint(3))
    ball = state.ball
    ball.position = np.array(
        [attack * np.random.uniform(-1700, 1700), attack * np.random.uniform(1400, 3400), 93.15],
        np.float32,
    )
    ball.linear_velocity = np.array(
        [attack * np.random.uniform(-150, 150), attack * np.random.uniform(-100, 200), 0],
        np.float32,
    )
    ball.angular_velocity = np.zeros(3, np.float32)
    direction = (
        np.array([attack * np.random.uniform(-650, 650), attack * 5120, 93.15]) - ball.position
    )
    direction /= np.linalg.norm(direction)
    side = np.array([-direction[1], direction[0], 0])
    offset = np.random.uniform(-80, 80) if difficulty == 0 else np.random.uniform(-700, 700)
    attacker = next(c for c in state.cars.values() if c.team_num == (0 if attack == 1 else 1))
    defender = next(c for c in state.cars.values() if c is not attacker)
    attacker.physics.position = (
        ball.position - direction * np.random.uniform(450, 1250) + side * offset
    ).astype(np.float32)
    attacker.physics.position[2] = 17
    delta = ball.position - attacker.physics.position
    yaw = np.arctan2(delta[1], delta[0]) + np.random.uniform(-0.15, 0.15)
    attacker.physics.euler_angles = np.array([0, yaw, 0], np.float32)
    attacker.physics.linear_velocity = np.array(
        [np.cos(yaw), np.sin(yaw), 0], np.float32
    ) * np.random.uniform(100, 650)
    if difficulty == 2:
        defender.physics.position = np.array(
            [attack * np.random.uniform(-650, 650), attack * 4300, 17], np.float32
        )
    else:
        defender.physics.position = np.array(
            [attack * np.random.choice([-1, 1]) * 3000, -attack * 2500, 17], np.float32
        )
    delta = ball.position - defender.physics.position
    defender.physics.euler_angles = np.array([0, np.arctan2(delta[1], delta[0]), 0], np.float32)
    defender.physics.linear_velocity = np.zeros(3, np.float32)
    for car in (attacker, defender):
        car.physics.angular_velocity = np.zeros(3, np.float32)
        car.boost_amount = float(np.random.uniform(30, 80))
    return difficulty
