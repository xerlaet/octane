"""Reload a local Octane checkpoint and verify policy inference in the simulator."""

import argparse
from pathlib import Path

import numpy as np

from octane.environment import build_env
from octane.policy import SavedPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="runs/<run>/checkpoints/<steps>")
    parser.add_argument("--steps", type=int, default=500)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    env = build_env()
    try:
        observations = env.reset()
        policy = SavedPolicy(args.checkpoint, env, observations)
        for _ in range(args.steps):
            actions = {
                agent: policy.action(agent, env.state, obs) for agent, obs in observations.items()
            }
            observations, rewards, terminated, truncated = env.step(actions)
            assert all(np.isfinite(reward) for reward in rewards.values())
            if any(terminated.values()) or any(truncated.values()):
                policy.reset()
                observations = env.reset()
    finally:
        env.close()
    print(f"Reloaded policy and completed {args.steps} simulator steps successfully.")


if __name__ == "__main__":
    main()
