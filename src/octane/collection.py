"""Batched collector boundary shared by native and Python development pools."""

from dataclasses import dataclass

import numpy as np


@dataclass
class StepBatch:
    observations: np.ndarray
    teachers: np.ndarray
    rewards: np.ndarray
    terminal: np.ndarray
    ended: np.ndarray
    terminal_observations: np.ndarray
    touches: np.ndarray
    goals: np.ndarray
    components: np.ndarray
    shot_diagnostics: np.ndarray | None = None
    airborne_contacts: np.ndarray | None = None

    def outputs(self):
        return [
            (
                self.observations[2 * i : 2 * i + 2],
                self.teachers[2 * i : 2 * i + 2],
                self.rewards[2 * i : 2 * i + 2],
                bool(self.terminal[i]),
                bool(self.ended[i]),
                self.terminal_observations[2 * i : 2 * i + 2],
                self.touches[2 * i : 2 * i + 2],
                self.goals[2 * i : 2 * i + 2],
                self.components[2 * i : 2 * i + 2],
            )
            + (
                (self.shot_diagnostics[2 * i : 2 * i + 2],)
                if self.shot_diagnostics is not None
                else ()
            )
            + (
                (self.airborne_contacts[2 * i : 2 * i + 2],)
                if self.airborne_contacts is not None
                else ()
            )
            for i in range(len(self.ended))
        ]

    @classmethod
    def from_outputs(cls, outputs):
        return cls(
            *(
                np.asarray([o[j] for o in outputs])
                if j in (3, 4)
                else np.concatenate([o[j] for o in outputs])
                for j in range(9)
            ),
            shot_diagnostics=np.concatenate([o[9] for o in outputs])
            if len(outputs[0]) > 9
            else None,
            airborne_contacts=np.concatenate([o[10] for o in outputs])
            if len(outputs[0]) > 10
            else None,
        )
