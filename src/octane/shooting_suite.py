"""Fixed ground-shot conversion trials using real RocketSim goals."""

import random

import numpy as np

from octane.development_env import DevelopmentEnv
from octane.observations import ACTIONS, encode
from octane.policy import SavedPolicy
from octane.shooting import contact_diagnostics, shooting_start


def schedule(seed, namespace, pairs):
    rows = []
    for index in range(pairs):
        trial_seed = int(np.random.SeedSequence([seed, namespace, index]).generate_state(1)[0])
        for team in (0, 1):
            rows.append(
                {
                    "trial": len(rows),
                    "seed": trial_seed,
                    "policy_team": team,
                    "difficulty": index % 3,
                }
            )
    return rows


def play_trial(policy, entry, seconds=8):
    env = DevelopmentEnv(entry["seed"])
    try:
        random.seed(entry["seed"])
        np.random.seed(entry["seed"])
        env.reset(2)
        state = env.env.state
        shooting_start(
            state, 1 if entry["policy_team"] == 0 else -1, difficulty=entry["difficulty"]
        )
        env.env.set_state(state)
        env.reward.reset(env.agents, env.env.state, {})
        env.env.truncation_cond.reset(env.agents, env.env.state, {})
        agent = env.agents[entry["policy_team"]]
        other = env.agents[1 - entry["policy_team"]]
        policy.reset()
        neutral = int(np.flatnonzero(np.all(ACTIONS == 0, axis=1))[0])
        touches = on_target = own_target = 0
        scored = conceded = False
        previous = env.env.state.ball.linear_velocity.copy()
        for step in range(round(seconds * 15)):
            state = env.env.state
            action = policy.action(agent, state, encode(agent, state))
            opponent = (
                env.teacher.action(other, state, None)
                if entry["difficulty"] == 2
                else np.array([neutral])
            )
            _, _, terminated, _ = env.env.step({agent: action, other: opponent})
            state = env.env.state
            touched = state.cars[agent].ball_touches > 0
            diag = contact_diagnostics(
                state.ball.position,
                previous,
                state.ball.linear_velocity,
                1 if entry["policy_team"] == 0 else -1,
                touched,
            )
            touches += int(touched)
            on_target += int(diag[0])
            own_target += int(diag[1])
            previous = state.ball.linear_velocity.copy()
            if any(terminated.values()):
                scored = state.scoring_team == entry["policy_team"]
                conceded = not scored
                break
        return {
            **entry,
            "scored": scored,
            "conceded": conceded,
            "touches": touches,
            "on_target_touches": on_target,
            "own_target_touches": own_target,
            "seconds": (step + 1) / 15,
        }
    finally:
        env.close()


def evaluate(checkpoint, entries, seconds=8):
    policy = SavedPolicy(checkpoint)
    rows = [play_trial(policy, e, seconds) for e in entries]
    return {
        "checkpoint": str(checkpoint),
        "complete": len(rows) == len(entries),
        "trials": rows,
        "summary": {
            "trials": len(rows),
            "goals": sum(r["scored"] for r in rows),
            "conversion_rate": sum(r["scored"] for r in rows) / len(rows),
            "conceded": sum(r["conceded"] for r in rows),
            "contact_trials": sum(r["touches"] > 0 for r in rows),
            "on_target_touch_fraction": sum(r["on_target_touches"] for r in rows)
            / max(sum(r["touches"] for r in rows), 1),
        },
    }
