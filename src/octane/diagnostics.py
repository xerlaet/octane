"""Periodic reward diagnostics in separate files for each simulator worker."""

import csv
import os
import random
from pathlib import Path

import numpy as np
from rlgym_ppo.util import RLGymV2GymWrapper


class DiagnosticWrapper(RLGymV2GymWrapper):
    def __init__(self, env, directory=None):
        super().__init__(env)
        self.directory = Path(directory) if directory else None
        self.steps = 0
        self.samples = 0
        self.sums = {}
        self.counts = {}

    def step(self, actions):
        result = super().step(actions)
        if self.directory:
            self.steps += 1
            for agent, values in self.rlgym_env.shared_info["reward_components"].items():
                self.samples += 1
                team = "blue" if self.rlgym_env.state.cars[agent].team_num == 0 else "orange"
                for key, value in values.items():
                    for column in (key, team + "_" + key):
                        self.sums[column] = self.sums.get(column, 0.0) + value
                        self.counts[column] = self.counts.get(column, 0) + 1
            if self.steps % 128 == 0:
                self.flush()
        return result

    def flush(self):
        if not self.directory or not self.samples:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"worker-{os.getpid()}.csv"
        new = not path.exists()
        with path.open("a", newline="") as stream:
            row = {
                "worker_env_steps": self.steps,
                "agent_samples": self.samples,
                **{k: v / self.counts[k] for k, v in self.sums.items()},
            }
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)
        self.samples = 0
        self.sums.clear()
        self.counts.clear()

    def reset(self):
        self.flush()
        # The worker seeds its action space, but not KickoffMutator's Python RNG.
        seed = int(self.action_space.np_random.integers(0, 2**32))
        random.seed(seed)
        np.random.seed(seed)
        return super().reset()

    def close(self):
        self.flush()
        super().close()
