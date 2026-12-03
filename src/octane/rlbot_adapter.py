"""RLBot v5 packet conversion; no RLBot dependency in the training environment.

Only standard soccar 1v1 is supported. Handbrake ramp and minimum boost duration
are estimates: the game API exposes button state rather than these engine fields.
"""

import numpy as np
from rlgym.rocket_league.api import Car, GameState, PhysicsObject
from rlgym.rocket_league.common_values import BOOST_LOCATIONS

from octane.environment import build_obs_builder


def vector(value):
    return np.array([value.x, value.y, value.z], dtype=np.float32)


def physics(value):
    result = PhysicsObject()
    result.position = vector(value.location)
    result.linear_velocity = vector(value.velocity)
    result.angular_velocity = vector(value.angular_velocity)
    r = value.rotation
    result.euler_angles = np.array([r.pitch, r.yaw, r.roll], dtype=np.float32)
    return result


class PacketAdapter:
    def __init__(self, field_info):
        locations = np.array([vector(p.location) for p in field_info.boost_pads])
        expected = np.array(BOOST_LOCATIONS)
        if locations.shape != expected.shape:
            raise ValueError("Octane requires the 34 boost pads of standard soccar")
        if not np.isfinite(locations).all():
            raise ValueError("Arena boost layout contains non-finite coordinates")
        # RLBot reports pad actor heights (~0.082/8); RLGym uses pickup heights
        # (70/73). Only the horizontal layout identifies the corresponding timers.
        distances = np.linalg.norm(expected[:, None, :2] - locations[None, :, :2], axis=2)
        self.pad_order = np.argmin(distances, axis=1)
        max_error = float(np.max(distances[np.arange(34), self.pad_order]))
        # Allow small coordinate rounding differences (including RLGym's 2uu
        # discrepancy at one pad), but still require a one-to-one standard layout.
        if len(set(self.pad_order)) != 34 or max_error > 5:
            raise ValueError(
                f"Arena boost layout differs from training (max XY error {max_error:.1f}uu, "
                f"{len(set(self.pad_order))}/34 unique pads)"
            )
        self.builder = build_obs_builder()
        self.reset()

    def reset(self):
        self.previous_time = None
        self.handbrake = {}
        self.boost_until = {}
        self.air_time = {}

    def state(self, packet):
        if len(packet.players) != 2 or {p.team for p in packet.players} != {0, 1}:
            raise ValueError("Octane requires exactly one car per team")
        if len(packet.balls) != 1 or len(packet.boost_pads) != 34:
            raise ValueError("Octane requires standard single-ball soccar")
        now = packet.match_info.seconds_elapsed
        dt = 0 if self.previous_time is None else now - self.previous_time
        if dt < 0 or dt > 0.5:
            self.reset()
            dt = 0
        self.previous_time = now
        state = GameState()
        state.tick_count = packet.match_info.frame_num
        state.ball = physics(packet.balls[0].physics)
        state.boost_pad_timers = np.array(
            [0 if p.is_active else p.timer for p in packet.boost_pads], dtype=np.float32
        )[self.pad_order]
        state.cars = {}
        for index, p in enumerate(packet.players):
            c = Car()
            c.team_num = p.team
            c.physics = physics(p.physics)
            c.boost_amount = p.boost
            c.demo_respawn_timer = max(0, p.demolished_timeout)
            # RLBot AirState: OnGround=0, Jumping=1, DoubleJumping=2, Dodging=3, InAir=4.
            c.on_ground = int(p.air_state) == 0
            c.is_jumping = int(p.air_state) == 1
            c.has_jumped = p.has_jumped
            c.has_double_jumped = p.has_double_jumped
            c.has_flipped = p.has_dodged
            c.flip_time = p.dodge_elapsed
            c.is_holding_jump = p.last_input.jump
            if c.on_ground or not c.has_jumped or c.is_jumping:
                self.air_time[index] = 0.0
            elif p.dodge_timeout >= 0:
                self.air_time[index] = max(0, 1.25 - p.dodge_timeout)
            else:
                self.air_time[index] = max(1.25, self.air_time.get(index, 0) + dt)
            c.air_time_since_jump = self.air_time[index]
            ramp = (5 if p.last_input.handbrake else -2) * dt
            self.handbrake[index] = float(np.clip(self.handbrake.get(index, 0) + ramp, 0, 1))
            c.handbrake = self.handbrake[index]
            if p.last_input.boost and p.boost > 0:
                self.boost_until[index] = now + 0.1
            c.boost_active_time = float(p.boost > 0 and now < self.boost_until.get(index, -1))
            c.supersonic_time = float(p.is_supersonic)
            state.cars[index] = c
        return state

    def observation(self, packet, index):
        state = self.state(packet)
        return self.builder.build_obs([index], state, {})[index]


class ActionClock:
    """Hold actions for eight physics frames, even when packet frames are skipped.

    Send immediately: RLBot/game transport supplies input latency. An extra
    artificial delayed action would add latency beyond the training engine's delay.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.last_frame = None
        self.next_frame = None

    def due(self, frame):
        if self.last_frame is not None and frame < self.last_frame:
            self.reset()
        self.last_frame = frame
        if self.next_frame is None or frame >= self.next_frame:
            self.next_frame = frame + 8
            return True
        return False
