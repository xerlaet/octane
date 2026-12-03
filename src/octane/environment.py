"""Shared RLGym v2 environment; keep observations/actions identical across experiments."""

import os
from pathlib import Path

import numpy as np


def build_env(*, evaluation=False, reward_weights=None):
    from rlgym.api import RLGym
    from rlgym.rocket_league.action_parsers import LookupTableAction, RepeatAction
    from rlgym.rocket_league.done_conditions import (
        AnyCondition,
        GoalCondition,
        NoTouchTimeoutCondition,
        TimeoutCondition,
    )
    from rlgym.rocket_league.sim import RocketSimEngine
    from rlgym.rocket_league.state_mutators import (
        FixedTeamSizeMutator,
        KickoffMutator,
        MutatorSequence,
    )

    from octane.rewards import StudyReward

    # Optional local assets, initialized once in each process before creating an arena.
    mesh_path = os.environ.get("OCTANE_MESH_DIR")
    if mesh_path:
        import RocketSim

        path = Path(mesh_path).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Arena mesh directory does not exist: {path}")
        RocketSim.init(str(path))

    return RLGym(
        state_mutator=MutatorSequence(
            FixedTeamSizeMutator(blue_size=1, orange_size=1), KickoffMutator()
        ),
        obs_builder=build_obs_builder(),
        action_parser=RepeatAction(LookupTableAction(), repeats=8),
        reward_fn=StudyReward(reward_weights),
        termination_cond=GoalCondition(),
        truncation_cond=None
        if evaluation
        else AnyCondition(
            NoTouchTimeoutCondition(timeout_seconds=30), TimeoutCondition(timeout_seconds=300)
        ),
        transition_engine=RocketSimEngine(),
    )


def build_training_env(reward_weights=None, diagnostics_dir=None):
    from octane.diagnostics import DiagnosticWrapper

    return DiagnosticWrapper(build_env(reward_weights=reward_weights), diagnostics_dir)


def build_obs_builder():
    """The observation contract shared by simulation and actual-game deployment."""
    from rlgym.rocket_league import common_values
    from rlgym.rocket_league.obs_builders import DefaultObs

    return DefaultObs(
        zero_padding=None,
        pos_coef=np.array(
            [
                1 / common_values.SIDE_WALL_X,
                1 / common_values.BACK_NET_Y,
                1 / common_values.CEILING_Z,
            ]
        ),
        ang_coef=1 / np.pi,
        lin_vel_coef=1 / common_values.CAR_MAX_SPEED,
        ang_vel_coef=1 / common_values.CAR_MAX_ANG_VEL,
        boost_coef=1 / 100,
    )
