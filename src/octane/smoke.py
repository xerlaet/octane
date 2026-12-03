"""Exercise actual physics, observations, actions, rewards, and episode resets."""

import argparse
import json
import random
import time

import numpy as np

from octane.environment import build_env


def run(steps=1000, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    env = build_env()
    started = time.perf_counter()
    episodes = 0
    try:
        obs = env.reset()
        assert len(obs) == 2, "Expected one blue and one orange car"
        shape = {str(agent): list(np.asarray(value).shape) for agent, value in obs.items()}
        for _ in range(steps):
            assert all(np.isfinite(value).all() for value in obs.values())
            actions = {agent: np.array([rng.integers(env.action_space(agent)[1])]) for agent in obs}
            obs, rewards, terminated, truncated = env.step(actions)
            assert all(np.isfinite(value) for value in rewards.values())
            if any(terminated.values()) or any(truncated.values()):
                episodes += 1
                obs = env.reset()
        assert all(np.isfinite(value).all() for value in obs.values())
        # Always exercise an explicit second reset, even for a short rollout.
        assert len(env.reset()) == 2
    finally:
        env.close()
    return {
        "steps": steps,
        "seed": seed,
        "completed_episodes": episodes,
        "observation_shapes": shape,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    print(json.dumps(run(args.steps, args.seed), indent=2))


if __name__ == "__main__":
    main()
