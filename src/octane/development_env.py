"""Isolated development environment: curricula, portable observations, reward diagnostics."""

import multiprocessing as mp
import random
import traceback

import numpy as np
from rlgym.rocket_league.state_mutators import KickoffMutator

from octane.environment import build_env
from octane.observations import ACTIONS, encode
from octane.opponents import BallChaser

DT = 8 / 120
GAMMA = 0.995
COMPONENTS = ("goal", "touch", "approach", "face", "impulse", "potential", "boost", "aerial")


class CurriculumStart:
    def __init__(self, profile="development_v1"):
        from octane.shooting import START_PROFILES

        if profile not in START_PROFILES:
            raise ValueError("Unknown start profile")
        self.profile = profile
        self.episode_steps = 900
        self.hard_deadline = False
        self.attacking_team = 0
        self.stage = 0
        self.kickoff = KickoffMutator()

    def apply(self, state, shared_info):
        self.kickoff.apply(state, shared_info)
        self.episode_steps = 900
        self.hard_deadline = False
        if self.profile == "kickoff_v1":
            return
        if self.profile in ("low_intercept_v1", "jump_shot_v1", "jump_shot_varied_v1"):
            from octane.interceptions import (
                JUMP_SHOT_STEPS,
                WINDOW_STEPS,
                interception_start,
                jump_shot_start,
                jump_shot_varied_start,
            )

            attack = 1 if np.random.randint(2) == 0 else -1
            sampler = (
                jump_shot_start if self.profile.startswith("jump_shot") else interception_start
            )
            if self.profile == "jump_shot_varied_v1" and np.random.random() < 0.5:
                sampler = jump_shot_varied_start
            self.attacking_team = sampler(state, attack)
            self.episode_steps = (
                JUMP_SHOT_STEPS if self.profile.startswith("jump_shot") else WINDOW_STEPS
            )
            self.hard_deadline = True
            return
        if self.profile == "shooting_v1" and np.random.random() < 0.4:
            from octane.shooting import shooting_start

            shooting_start(state, 1 if np.random.randint(2) == 0 else -1)
            return
        draw = np.random.random()
        # Always retain actual kickoffs. Shooting/approach starts emphasize easy
        # ground contacts early; later stages include more general ground play.
        if draw < 0.3:
            return
        shooting = draw < (0.8 if self.stage == 0 else 0.55)
        ball = state.ball
        ball.position = np.array(
            [np.random.uniform(-1800, 1800), np.random.uniform(-2800, 2800), 93.15],
            dtype=np.float32,
        )
        ball.linear_velocity = np.array(
            [np.random.uniform(-300, 300), np.random.uniform(-300, 300), 0], dtype=np.float32
        )
        favored = np.random.randint(2)
        for index, car in enumerate(state.cars.values()):
            attack = 1 if car.team_num == 0 else -1
            if shooting and index == favored:
                offset = np.array(
                    [np.random.uniform(-250, 250), -attack * np.random.uniform(400, 1300), 0]
                )
                pos = ball.position + offset
            else:
                pos = np.array([np.random.uniform(-3000, 3000), np.random.uniform(-4200, 4200), 17])
            pos[0] = np.clip(pos[0], -3500, 3500)
            pos[1] = np.clip(pos[1], -4500, 4500)
            pos[2] = 17
            delta = ball.position - pos
            yaw = np.arctan2(delta[1], delta[0]) + np.random.uniform(-0.7, 0.7)
            car.physics.position = pos.astype(np.float32)
            car.physics.euler_angles = np.array([0, yaw, 0], dtype=np.float32)
            car.physics.linear_velocity = np.array(
                [np.cos(yaw), np.sin(yaw), 0], dtype=np.float32
            ) * np.random.uniform(0, 900)
            car.boost_amount = np.random.uniform(20, 100)
            if self.stage >= 2 and not shooting and np.random.random() < 0.15:
                # Low recoveries rather than high, hard-to-explore aerial spawns.
                car.physics.position[2] = np.random.uniform(100, 400)
                car.physics.euler_angles = np.array(
                    [np.random.uniform(-1, 1), yaw, np.random.uniform(-1, 1)], dtype=np.float32
                )


class DevelopmentReward:
    """Event terms plus per-second shaping. Stage changes happen at episode reset.

    Potential uses gamma*Phi(next)-Phi(prev); terminal Phi=0, timeouts bootstrap.
    Touch counts are capped per action, and high-impact rewards require contact.
    """

    def __init__(self, profile="development_v1"):
        from octane.shooting import component_names

        self.profile = profile
        self.component_names = component_names(profile)
        self.task_horizon_ticks = None
        self.stage = 0

    @staticmethod
    def potential(state):
        b = state.ball.position
        # Bounded geometric advantage for blue, negated for orange.
        to_orange = np.linalg.norm(b - np.array([0, 5120, 321]))
        to_blue = np.linalg.norm(b - np.array([0, -5120, 321]))
        return float((to_blue - to_orange) / 10240)

    def reset(self, agents, initial_state, shared_info):
        self.initial_tick = initial_state.tick_count
        self.previous_ball_velocity = initial_state.ball.linear_velocity.copy()
        self.previous_potential = self.potential(initial_state)
        self.previous_boost = {
            a: np.sqrt(c.boost_amount / 100) for a, c in initial_state.cars.items()
        }
        self.components = {}

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        task_terminal = state.goal_scored or (
            self.task_horizon_ticks is not None
            and state.tick_count - self.initial_tick >= self.task_horizon_ticks
        )
        phi = 0.0 if task_terminal else self.potential(state)
        ball = state.ball
        impulse = ball.linear_velocity - self.previous_ball_velocity
        from octane.shooting import contact_diagnostics

        self.shot_diagnostics = []
        totals = {}
        for agent in agents:
            car = state.cars[agent]
            attack = 1 if car.team_num == 0 else -1
            delta = ball.position - car.physics.position
            distance = max(np.linalg.norm(delta), 1)
            toward = np.dot(car.physics.linear_velocity, delta / distance) / 2300
            facing = np.dot(car.physics.forward, delta / distance)
            touch = float(car.ball_touches > 0)
            goal_delta = np.array([0, attack * 5120, 321]) - ball.position
            useful = float(
                np.clip(
                    np.dot(impulse, goal_delta / max(np.linalg.norm(goal_delta), 1)) / 2300, -1, 1
                )
            )
            boost = np.sqrt(car.boost_amount / 100)
            parts = {
                "goal": 10.0 * (1 if state.scoring_team == car.team_num else -1)
                if state.goal_scored
                else 0.0,
                "touch": touch * (1.0 if self.stage == 0 else 0.25),
                "approach": DT * (0.75 if self.stage == 0 else 0.25) * np.clip(toward, 0, 1),
                "face": DT * (0.1 if self.stage == 0 else 0.02) * max(0, facing),
                "impulse": touch * useful * (0.5 if self.stage == 0 else 2.0),
                "potential": attack
                * (GAMMA * phi - self.previous_potential)
                * (1 if self.stage == 0 else 3),
                "boost": 0.2 * max(0, boost - self.previous_boost[agent]),
                "aerial": touch * 0.5 * np.clip((car.physics.position[2] - 150) / 1000, 0, 1)
                if self.stage >= 2
                else 0.0,
            }
            shot = contact_diagnostics(
                ball.position, self.previous_ball_velocity, ball.linear_velocity, attack, touch
            )
            self.shot_diagnostics.append(shot)
            if self.profile == "goal_directed_v1":
                parts["touch"] = touch * 0.1
                parts["approach"] = DT * 0.1 * np.clip(toward, 0, 1)
                parts.pop("impulse")
                parts["contact_quality"] = 2 * float(np.clip(shot[2], -1, 1))
            if car.is_demoed:
                for name in ("approach", "face", "boost"):
                    parts[name] = 0.0
            self.components[agent] = parts
            totals[agent] = float(sum(parts.values()))
            self.previous_boost[agent] = boost
        self.previous_ball_velocity = ball.linear_velocity.copy()
        self.previous_potential = phi
        return totals


class DevelopmentEnv:
    def __init__(self, seed, reward_profile="development_v1", start_profile="development_v1"):
        random.seed(seed)
        np.random.seed(seed)
        self.env = build_env()
        # Keep historical defaults isolated from the development track.
        from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, MutatorSequence

        self.start = CurriculumStart(start_profile)
        self.reward = DevelopmentReward(reward_profile)
        self.env.state_mutator = MutatorSequence(
            FixedTeamSizeMutator(blue_size=1, orange_size=1), self.start
        )
        self.env.reward_fn = self.reward
        self.teacher = BallChaser()
        self.previous = {}
        self.stage = 0
        self.age = 0
        self.reset(0)

    def reset(self, stage):
        self.stage = stage
        self.start.stage = self.reward.stage = stage
        self.env.reset()
        self.reward.task_horizon_ticks = (
            self.start.episode_steps * 8 if self.start.hard_deadline else None
        )
        self.agents = list(self.env.state.cars)
        self.previous = {a: np.zeros(8) for a in self.agents}
        self.age = 0

    def observations(self):
        state = self.env.state
        return np.stack([encode(a, state, self.previous[a]) for a in self.agents])

    def teachers(self):
        return np.array([self.teacher.action(a, self.env.state, None)[0] for a in self.agents])

    def step(self, actions, stage):
        action_dict = {a: np.array([int(v)]) for a, v in zip(self.agents, actions, strict=True)}
        _, rewards, terminated, truncated = self.env.step(action_dict)
        self.age += 1
        state = self.env.state
        touch = np.array([float(state.cars[a].ball_touches > 0) for a in self.agents])
        goals = np.array(
            [
                float(state.scoring_team == state.cars[a].team_num) if state.goal_scored else 0
                for a in self.agents
            ]
        )
        components = np.array(
            [
                [self.reward.components[a][name] for name in self.reward.component_names]
                for a in self.agents
            ],
            dtype=np.float32,
        )
        shot_diagnostics = np.asarray(self.reward.shot_diagnostics, dtype=np.float32)
        for a, action in zip(self.agents, actions, strict=True):
            self.previous[a] = ACTIONS[int(action)]
        # Bound unproductive episodes more aggressively; bootstrap a timeout.
        terminal = any(terminated.values()) or (
            self.start.hard_deadline and self.age >= self.start.episode_steps
        )
        timeout = any(truncated.values()) or self.age >= self.start.episode_steps
        next_obs = self.observations()
        ended = terminal or timeout
        airborne = np.array(
            [
                touch[i] and state.cars[a].physics.position[2] > 70 and state.ball.position[2] > 180
                for i, a in enumerate(self.agents)
            ],
            dtype=np.float32,
        )
        if ended:
            self.reset(stage)
        return (
            self.observations() if ended else next_obs,
            self.teachers(),
            np.array([rewards[a] for a in self.agents], dtype=np.float32),
            terminal,
            ended,
            next_obs,
            touch,
            goals,
            components,
            shot_diagnostics,
            airborne,
        )

    def close(self):
        self.env.close()


def _worker(connection, seed, reward_profile, start_profile):
    env = None
    try:
        env = DevelopmentEnv(seed, reward_profile, start_profile)
        connection.send((env.observations(), env.teachers()))
        while True:
            message = connection.recv()
            if message is None:
                break
            if isinstance(message, dict) and "reset" in message:
                env.reset(message["reset"])
                connection.send((env.observations(), env.teachers()))
            else:
                connection.send(env.step(*message))
    except EOFError:
        pass
    except Exception:
        connection.send({"error": traceback.format_exc()})
    finally:
        if env is not None:
            env.close()
        connection.close()


class EnvPool:
    """Spawned CPU simulators; only compact numeric arrays cross process boundaries."""

    def __init__(
        self, workers, seed, reward_profile="development_v1", start_profile="development_v1"
    ):
        if start_profile in ("low_intercept_v1", "jump_shot_v1", "jump_shot_varied_v1"):
            raise ValueError(f"{start_profile} requires the native collector")
        self.connections, self.processes = [], []
        context = mp.get_context("spawn")
        try:
            self.interception_workers = (
                np.arange(workers) < max(1, round(workers * 0.1))
                if start_profile == "low_intercept_v1"
                else np.zeros(workers, dtype=bool)
            )
            self.interception_mask = np.repeat(self.interception_workers, 2)
            self.interception_teams = np.zeros(workers, dtype=int)
            for worker_index, worker_seed in enumerate(
                np.random.SeedSequence(seed).generate_state(workers)
            ):
                parent, child = context.Pipe()
                process = context.Process(
                    target=_worker,
                    args=(child, int(worker_seed), reward_profile, start_profile),
                    daemon=True,
                )
                process.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
            initial = [self.receive(c) for c in self.connections]
            self.observations = np.concatenate([x[0] for x in initial])
            self.teachers = np.concatenate([x[1] for x in initial])
        except BaseException:
            self.close()
            raise

    @staticmethod
    def receive(connection):
        if not connection.poll(60):
            raise TimeoutError("Simulator worker did not respond within 60 seconds")
        message = connection.recv()
        if isinstance(message, dict):
            raise RuntimeError(message["error"])
        return message

    def step(self, actions, stage):
        for i, connection in enumerate(self.connections):
            connection.send((actions[2 * i : 2 * i + 2], stage))
        outputs = [self.receive(c) for c in self.connections]
        self.observations = np.concatenate([x[0] for x in outputs])
        self.teachers = np.concatenate([x[1] for x in outputs])
        return outputs

    def reset_all(self, stage):
        for connection in self.connections:
            connection.send({"reset": stage})
        initial = [self.receive(c) for c in self.connections]
        self.observations = np.concatenate([x[0] for x in initial])
        self.teachers = np.concatenate([x[1] for x in initial])

    def step_batch(self, actions, stage):
        from octane.collection import StepBatch

        return StepBatch.from_outputs(self.step(actions, stage))

    def close(self):
        for c in self.connections:
            try:
                c.send(None)
            except (BrokenPipeError, OSError):
                pass
        for p in self.processes:
            p.join(timeout=3)
            if p.is_alive():
                p.terminate()
                p.join(timeout=3)
        for c in self.connections:
            c.close()
