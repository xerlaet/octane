"""Low jump-interception curriculum and bounded real-contact assessment."""

import random

import numpy as np

from octane.observations import ACTIONS, encode
from octane.shooting import shooting_start

WINDOW_STEPS = 12


def interception_start(state, attack):
    shooting_start(state, attack, difficulty=0)
    ball = state.ball
    ball.position[2] = np.random.uniform(250, 290)
    ball.linear_velocity = np.array(
        [
            attack * np.random.uniform(-80, 80),
            attack * np.random.uniform(150, 350),
            np.random.uniform(200, 240),
        ],
        np.float32,
    )
    attacker = next(c for c in state.cars.values() if c.team_num == (0 if attack == 1 else 1))
    direction = np.array([0, attack, 0], np.float32)
    attacker.physics.position = ball.position - direction * np.random.uniform(650, 850)
    attacker.physics.position[2] = 17
    attacker.physics.euler_angles = np.array([0, attack * np.pi / 2, 0], np.float32)
    attacker.physics.linear_velocity = direction * np.random.uniform(800, 1000)
    return 0 if attack == 1 else 1


JUMP_SHOT_STEPS = 60
DRILL_PROFILES = ("low_intercept_v1", "jump_shot_v1", "jump_shot_varied_v1")


def jump_shot_start(state, attack):
    """A rising-ball jump shot aligned through the ball toward the goal mouth."""
    shooting_start(state, attack, difficulty=0)
    ball = state.ball
    ball.position[2] = np.random.uniform(250, 290)
    target = np.array([attack * np.random.uniform(-500, 500), attack * 5120, 0])
    direction = target - ball.position
    direction[2] = 0
    direction /= np.linalg.norm(direction)
    side = np.array([-direction[1], direction[0], 0])
    ball.linear_velocity = (
        direction * np.random.uniform(150, 300) + side * np.random.uniform(-30, 30)
    ).astype(np.float32)
    ball.linear_velocity[2] = np.random.uniform(200, 240)
    attacker = next(c for c in state.cars.values() if c.team_num == (0 if attack == 1 else 1))
    attacker.physics.position = (
        ball.position - direction * np.random.uniform(650, 850) + side * np.random.uniform(-25, 25)
    ).astype(np.float32)
    attacker.physics.position[2] = 17
    attacker.physics.euler_angles = np.array(
        [0, np.arctan2(direction[1], direction[0]), 0], np.float32
    )
    attacker.physics.linear_velocity = (direction * np.random.uniform(800, 1000)).astype(np.float32)
    attacker.boost_amount = float(np.random.uniform(60, 100))
    return 0 if attack == 1 else 1


def jump_shot_varied_start(state, attack):
    """Keep a reachable low shot while varying incidental reset cues."""
    from rlgym.rocket_league.common_values import BOOST_LOCATIONS

    team = jump_shot_start(state, attack)
    attacker = next(c for c in state.cars.values() if c.team_num == team)
    defender = next(c for c in state.cars.values() if c.team_num != team)
    state.ball.position[1] = attack * np.random.uniform(-3000, 3400)
    target = np.array([attack * np.random.uniform(-500, 500), attack * 5120, 0])
    direction = target - state.ball.position
    direction[2] = 0
    direction = (direction / np.linalg.norm(direction)).astype(np.float32)
    attacker.physics.euler_angles = np.array(
        [0, np.arctan2(direction[1], direction[0]), 0], np.float32
    )
    ball_speed = np.random.uniform(150, 300)
    state.ball.linear_velocity[:2] = direction[:2] * ball_speed
    side = np.array([-direction[1], direction[0], 0], np.float32)
    attacker.boost_amount = float(np.random.uniform(0, 100))
    speed = (
        np.random.uniform(1000, 1400)
        if attacker.boost_amount < 30
        else np.random.uniform(800, 1200)
    )
    closing = speed - float(state.ball.linear_velocity @ direction)
    time_to_contact = np.random.uniform(0.50, 0.65)
    acceleration = 0 if attacker.boost_amount < 30 else 1000
    gap = closing * time_to_contact + 0.5 * acceleration * time_to_contact**2 + 100
    attacker.physics.position = (
        state.ball.position - direction * gap + side * np.random.uniform(-35, 35)
    ).astype(np.float32)
    attacker.physics.position[2] = 17
    attacker.physics.linear_velocity = (direction * speed).astype(np.float32)
    if np.random.random() < 0.6:
        defender.physics.position = (
            state.ball.position
            + direction * np.random.uniform(400, 1400)
            + side * np.random.uniform(-800, 800)
        ).astype(np.float32)
        defender.physics.position[0] = np.clip(defender.physics.position[0], -3500, 3500)
        defender.physics.position[1] = np.clip(defender.physics.position[1], -4700, 4700)
        defender.physics.position[2] = 17
    else:
        defender.physics.position = np.array(
            [np.random.uniform(-3000, 3000), np.random.uniform(-4200, 4200), 17], np.float32
        )
    delta = state.ball.position - defender.physics.position
    defender.physics.euler_angles = np.array([0, np.arctan2(delta[1], delta[0]), 0], np.float32)
    defender.physics.linear_velocity = np.array(
        [np.random.uniform(-400, 400), np.random.uniform(-400, 400), 0], np.float32
    )
    defender.boost_amount = float(np.random.uniform(0, 100))
    durations = np.array([10 if p[2] == 73 else 4 for p in BOOST_LOCATIONS], np.float32)
    state.boost_pad_timers = np.where(
        np.random.random(34) < 0.35, np.random.uniform(0.1, 1, 34) * durations, 0
    ).astype(np.float32)
    return team


def schedule(seed, namespace, pairs, profile=None):
    return [
        {
            **({"profile": profile} if profile else {}),
            "trial": 2 * i + team,
            "seed": int(np.random.SeedSequence([seed, namespace, i]).generate_state(1)[0]),
            "policy_team": team,
        }
        for i in range(pairs)
        for team in (0, 1)
    ]


def evaluate(checkpoint, entries):
    from octane.development_env import DevelopmentEnv
    from octane.policy import SavedPolicy

    policy = SavedPolicy(checkpoint)
    neutral = int(np.flatnonzero(np.all(ACTIONS == 0, axis=1))[0])
    rows = []
    for entry in entries:
        env = DevelopmentEnv(entry["seed"])
        try:
            random.seed(entry["seed"])
            np.random.seed(entry["seed"])
            env.reset(2)
            state = env.env.state
            sampler = {
                "jump_shot_v1": jump_shot_start,
                "jump_shot_varied_v1": jump_shot_varied_start,
            }.get(entry.get("profile"), interception_start)
            sampler(state, 1 if entry["policy_team"] == 0 else -1)
            env.env.set_state(state)
            env.reward.reset(env.agents, env.env.state, {})
            env.env.truncation_cond.reset(env.agents, env.env.state, {})
            agent, other = env.agents[entry["policy_team"]], env.agents[1 - entry["policy_team"]]
            policy.reset()
            air = False
            contact = False
            jumped = False
            scored = False
            steps = (
                JUMP_SHOT_STEPS
                if str(entry.get("profile", "")).startswith("jump_shot")
                else WINDOW_STEPS
            )
            for _ in range(steps):
                state = env.env.state
                action = policy.action(agent, state, encode(agent, state))
                jumped = jumped or bool(ACTIONS[int(action[0]), 5])
                env.env.step({agent: action, other: np.array([neutral])})
                state = env.env.state
                car = state.cars[agent]
                contact = contact or car.ball_touches > 0
                air = air or (
                    car.ball_touches > 0
                    and car.physics.position[2] > 70
                    and state.ball.position[2] > 180
                )
                if state.goal_scored:
                    scored = state.scoring_team == entry["policy_team"]
                    break
            rows.append(
                {
                    **entry,
                    "airborne_contact": bool(air),
                    "any_contact": bool(contact),
                    "jump_chosen": bool(jumped),
                    "scored": bool(scored),
                    "goal_after_airborne_contact": bool(scored and air),
                }
            )
        finally:
            env.close()
    return {
        "checkpoint": str(checkpoint),
        "complete": len(rows) == len(entries),
        "trials": rows,
        "summary": {
            "trials": len(rows),
            "airborne_contacts": sum(r["airborne_contact"] for r in rows),
            "airborne_success_rate": sum(r["airborne_contact"] for r in rows) / len(rows),
            "jump_trials": sum(r["jump_chosen"] for r in rows),
            "goals": sum(r["scored"] for r in rows),
            "goals_after_airborne_contact": sum(r["goal_after_airborne_contact"] for r in rows),
        },
    }
