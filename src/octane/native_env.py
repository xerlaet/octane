"""Native simulator/features/rewards with the existing Python curriculum at reset."""

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
from rlgym.rocket_league.api import GameState, PhysicsObject
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator

from octane.collection import StepBatch
from octane.development_env import CurriculumStart
from octane.native_build import SOURCE_REVISION
from octane.observations import ACTIONS


def build_info():
    from octane import _native

    path = Path(_native.__file__)
    info = json.loads(path.with_name("_native_build.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["binary_sha256"]:
        raise RuntimeError("Native binary differs from build manifest; rebuild it")
    root = Path(__file__).resolve().parents[2]
    for name, digest in info["sources"].items():
        source = root / name
        if source.exists() and hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise RuntimeError("Native sources changed; rebuild the collector")
    return info


def pack_state(state):
    """Explicit reset/debug transport; never used for per-step collection."""
    ball = np.concatenate(
        [state.ball.position, state.ball.linear_velocity, state.ball.angular_velocity]
    ).astype(np.float32)
    rows = []
    for car in state.cars.values():
        p = car.physics
        rows.append(
            np.concatenate(
                [
                    p.position,
                    p.linear_velocity,
                    p.angular_velocity,
                    p.rotation_mtx.T.ravel(),
                    [car.boost_amount],
                    car.wheels_with_contact,
                    [
                        car.demo_respawn_timer,
                        car.has_jumped,
                        car.is_holding_jump,
                        car.has_flipped,
                        car.has_double_jumped,
                        car.air_time_since_jump,
                        car.is_jumping,
                        car.jump_time,
                        car.flip_time,
                    ],
                    car.flip_torque,
                    [
                        car.supersonic_time,
                        car.boost_active_time,
                        car.handbrake,
                        car.is_autoflipping,
                        car.autoflip_timer,
                        car.autoflip_direction,
                        car.ball_touches,
                        car.on_ground,
                    ],
                ]
            )
        )
    return (
        ball,
        np.asarray(rows, dtype=np.float32),
        np.asarray(state.boost_pad_timers, dtype=np.float32),
    )


def unpack_state(ball, cars, pads, ticks):
    """RLGym view for independent observation/reward parity tests and debugging."""
    state = GameState()
    state.tick_count = ticks
    state.ball = PhysicsObject()
    state.ball.position = ball[:3].copy()
    state.ball.linear_velocity = ball[3:6].copy()
    state.ball.angular_velocity = ball[6:9].copy()
    state.ball.rotation_mtx = np.eye(3, dtype=np.float32)
    state.goal_scored = abs(ball[1]) > 5215.5
    state.boost_pad_timers = pads.copy()
    state.cars = {}
    FixedTeamSizeMutator().apply(state, {})
    for c, p in zip(state.cars.values(), cars, strict=True):
        c.physics.position = p[:3].copy()
        c.physics.linear_velocity = p[3:6].copy()
        c.physics.angular_velocity = p[6:9].copy()
        c.physics.rotation_mtx = p[9:18].reshape(3, 3).T.copy()
        c.boost_amount = p[18]
        c.wheels_with_contact = tuple(p[19:23].astype(bool))
        c.demo_respawn_timer = p[23]
        c.has_jumped, c.is_holding_jump, c.has_flipped, c.has_double_jumped = p[24:28].astype(bool)
        c.air_time_since_jump = p[28]
        c.is_jumping = bool(p[29])
        c.jump_time, c.flip_time = p[30:32]
        c.flip_torque = p[32:35].copy()
        c.supersonic_time, c.boost_active_time, c.handbrake = p[35:38]
        c.is_autoflipping = bool(p[38])
        c.autoflip_timer, c.autoflip_direction = p[39:41]
        c.ball_touches = int(p[41])
    return state


class ResetGenerator:
    """Same mutators and per-environment RNG streams as spawned Python workers."""

    def __init__(self, seed, start_profile="development_v1"):
        self.python_rng = random.Random(seed).getstate()
        self.numpy_rng = np.random.RandomState(seed).get_state()
        self.start = CurriculumStart(start_profile)

    def state(self, stage):
        caller_python, caller_numpy = random.getstate(), np.random.get_state()
        try:
            random.setstate(self.python_rng)
            np.random.set_state(self.numpy_rng)
            state = GameState()
            state.cars = {}
            state.ball = PhysicsObject()
            state.boost_pad_timers = np.zeros(34, dtype=np.float32)
            FixedTeamSizeMutator().apply(state, {})
            self.start.stage = stage
            self.start.apply(state, {})
            self.python_rng, self.numpy_rng = random.getstate(), np.random.get_state()
            return state
        finally:
            random.setstate(caller_python)
            np.random.set_state(caller_numpy)


class NativeEnvPool:
    """In-process arenas stepped concurrently without Python state conversion/IPC.

    Arrays returned by a step own their storage and survive later steps. Reset
    observations are separate from timeout/terminal observations used by GAE.
    """

    def __init__(
        self,
        workers,
        seed,
        threads=None,
        reward_profile="development_v1",
        start_profile="development_v1",
        drill_fraction=0.1,
    ):
        from rlgym.rocket_league.common_values import BOOST_LOCATIONS
        from rlgym.rocket_league.sim import rocketsim_engine

        from octane import _native

        build_info()
        if _native.rocketsim_source != SOURCE_REVISION:
            raise RuntimeError("Rebuild the native collector: RocketSim source mismatch")
        meshes = os.environ.get("OCTANE_MESH_DIR") or str(
            Path(rocketsim_engine.__file__).parent / "collision_meshes"
        )
        if not Path(meshes).is_dir():
            raise FileNotFoundError(meshes)
        if not 0 < drill_fraction <= 1:
            raise ValueError("Drill fraction must be in (0, 1]")
        self.workers = workers
        self.native = _native.Pool(
            workers,
            threads or workers,
            meshes,
            ACTIONS,
            np.asarray(BOOST_LOCATIONS, dtype=np.float32),
        )
        from octane.shooting import component_names

        self.component_names = component_names(reward_profile)
        self.native.set_goal_directed(reward_profile == "goal_directed_v1")
        seeds = np.random.SeedSequence(seed).generate_state(workers)
        self.interception_workers = (
            np.arange(workers) < max(1, round(workers * drill_fraction))
            if start_profile in ("low_intercept_v1", "jump_shot_v1", "jump_shot_varied_v1")
            else np.zeros(workers, dtype=bool)
        )
        self.interception_mask = np.repeat(self.interception_workers, 2)
        self.interception_teams = np.zeros(workers, dtype=int)
        self.resetters = [
            ResetGenerator(
                int(s),
                start_profile
                if self.interception_workers[i]
                else "shooting_v1"
                if start_profile in ("low_intercept_v1", "jump_shot_v1", "jump_shot_varied_v1")
                else start_profile,
            )
            for i, s in enumerate(seeds)
        ]
        for i in range(workers):
            self.reset(i, 0, refresh=False)
        self.observations, self.teachers = self.native.observe()

    def reset(self, index, stage, state=None, *, refresh=True):
        state = self.resetters[index].state(stage) if state is None else state
        self.native.reset(index, *pack_state(state), stage)
        start = self.resetters[index].start
        self.native.set_episode_limit(index, start.episode_steps, start.hard_deadline)
        self.interception_teams[index] = start.attacking_team
        if refresh:
            self.observations, self.teachers = self.native.observe()

    def step_batch(self, actions, stage):
        if stage not in (0, 1, 2):
            raise ValueError("Invalid curriculum stage")
        terminal_obs, teachers, rewards, terminal, ended, touch, goals, parts = self.native.step(
            actions
        )
        shot_diagnostics = self.native.diagnostics()
        airborne = self.native.air_contacts()
        self.observations, self.teachers = terminal_obs, teachers
        if ended.any():
            for i in np.flatnonzero(ended):
                self.reset(int(i), stage, refresh=False)
            self.observations, self.teachers = self.native.observe()
        return StepBatch(
            self.observations,
            self.teachers,
            rewards,
            terminal,
            ended,
            terminal_obs,
            touch,
            goals,
            parts,
            shot_diagnostics,
            airborne,
        )

    def step(self, actions, stage):
        return self.step_batch(actions, stage).outputs()

    def reset_all(self, stage):
        for i in range(self.workers):
            self.reset(i, stage, refresh=False)
        self.observations, self.teachers = self.native.observe()

    def reset_rng_states(self):
        return [(r.python_rng, r.numpy_rng) for r in self.resetters]

    def restore_reset_rng_states(self, states, stage):
        if len(states) != self.workers:
            raise ValueError("Resume requires the original arena count")
        for i, (python_rng, numpy_rng) in enumerate(states):
            self.resetters[i].python_rng = python_rng
            self.resetters[i].numpy_rng = numpy_rng
            self.reset(i, stage, refresh=False)
        self.observations, self.teachers = self.native.observe()

    def state(self, index):
        return unpack_state(*self.native.state(index))

    def close(self):
        self.native = None
