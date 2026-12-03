"""One checkpoint loader shared by rollout and match evaluation."""

import json
from pathlib import Path

import numpy as np
import torch


class SavedPolicy:
    def __init__(
        self, checkpoint, env=None, observations=None, *, observation_size=92, action_count=90
    ):
        from rlgym_ppo.ppo import DiscreteFF

        torch.set_num_threads(1)
        self.checkpoint = Path(checkpoint).resolve()
        self.config = json.loads((self.checkpoint.parent.parent / "metadata.json").read_text())[
            "config"
        ]
        self.observation_version = self.config.get("observation_version", "default_v1")
        if self.observation_version != "default_v1":
            from octane.observations import ACTION_SHA256, OBSERVATION_SIZE, OBSERVATION_VERSION

            if self.observation_version != OBSERVATION_VERSION:
                raise ValueError(f"Unsupported observation version: {self.observation_version}")
            if self.config.get("action_sha256") != ACTION_SHA256:
                raise ValueError("Checkpoint action table differs from deployment")
            if self.config.get("observation_size") != OBSERVATION_SIZE:
                raise ValueError("Checkpoint observation size differs from deployment")
            observation_size = OBSERVATION_SIZE
        elif observations is not None:
            agent = next(iter(observations))
            observation_size = len(observations[agent])
            action_count = env.action_space(agent)[1]
        self.model = DiscreteFF(observation_size, action_count, self.config["hidden_sizes"], "cpu")
        self.model.load_state_dict(
            torch.load(self.checkpoint / "PPO_POLICY.pt", map_location="cpu", weights_only=True)
        )
        self.model.eval()
        if any(not torch.isfinite(p).all() for p in self.model.parameters()):
            raise ValueError("Checkpoint contains non-finite parameters")
        self.reset()

    def reset(self):
        self.previous_actions = {}
        self.previous_ticks = {}

    @torch.inference_mode()
    def action(self, agent, state, observation):
        if self.observation_version != "default_v1":
            from octane.observations import encode

            if state.tick_count < self.previous_ticks.get(agent, -1):
                self.previous_actions.pop(agent, None)
            observation = encode(agent, state, self.previous_actions.get(agent))
        if not np.isfinite(observation).all():
            raise ValueError("Non-finite policy observation")
        action, _ = self.model.get_action(observation, deterministic=True)
        if self.observation_version != "default_v1":
            from octane.observations import ACTIONS

            self.previous_actions[agent] = ACTIONS[int(action)]
            self.previous_ticks[agent] = state.tick_count
        return np.array([int(action)], dtype=np.int64)
