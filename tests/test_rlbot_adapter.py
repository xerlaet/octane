"""Verify the game bridge without launching Rocket League or importing RLBot."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
from rlgym.rocket_league.common_values import BOOST_LOCATIONS

from octane.environment import build_env
from octane.rlbot_adapter import ActionClock, PacketAdapter


def vec(a):
    return NS(x=float(a[0]), y=float(a[1]), z=float(a[2]))


def packet_physics(p):
    r = p.euler_angles
    return NS(
        location=vec(p.position),
        velocity=vec(p.linear_velocity),
        angular_velocity=vec(p.angular_velocity),
        rotation=NS(pitch=r[0], yaw=r[1], roll=r[2]),
    )


def from_state(state):
    players = []
    for c in state.cars.values():
        players.append(
            NS(
                team=c.team_num,
                physics=packet_physics(c.physics),
                boost=c.boost_amount,
                demolished_timeout=c.demo_respawn_timer or -1,
                air_state=0 if c.on_ground else 4,
                has_jumped=c.has_jumped,
                has_double_jumped=c.has_double_jumped,
                has_dodged=c.has_flipped,
                dodge_elapsed=c.flip_time,
                dodge_timeout=1.25 - c.air_time_since_jump,
                last_input=NS(jump=c.is_holding_jump, handbrake=False, boost=False),
                is_supersonic=c.is_supersonic,
            )
        )
    return NS(
        players=players,
        balls=[NS(physics=packet_physics(state.ball))],
        boost_pads=[NS(is_active=t == 0, timer=t) for t in state.boost_pad_timers],
        match_info=NS(seconds_elapsed=0.0, frame_num=0),
    )


def field():
    return NS(boost_pads=[NS(location=vec(p)) for p in BOOST_LOCATIONS])


def test_packet_observations_match_training_both_teams():
    env = build_env()
    try:
        env.reset()
        state = env.state
        # Nonzero velocities, arbitrary rotations and asymmetric pad timers exercise
        # normalization, axis conventions and orange inversion beyond kickoff zeros.
        state.ball.position = np.array([234, -543, 321], dtype=np.float32)
        state.ball.linear_velocity = np.array([123, 456, -78], dtype=np.float32)
        state.ball.angular_velocity = np.array([-1, 2, 3], dtype=np.float32)
        state.boost_pad_timers = np.arange(34, dtype=np.float32) / 10
        state._inverted_boost_pad_timers = None
        state._inverted_ball = None
        for n, c in enumerate(state.cars.values()):
            c.physics.euler_angles = np.array([0.3, -0.7 + n, 0.2])
            c.physics.linear_velocity = np.array([234, -123, 90], dtype=np.float32)
            c.physics.angular_velocity = np.array([1, -2, 3], dtype=np.float32)
            c.boost_amount = 24 + n * 30
            c._inverted_physics = None
        adapter = PacketAdapter(field())
        packet = from_state(state)
        expected = env.obs_builder.build_obs(list(state.cars), state, {})
        for index, agent in enumerate(state.cars):
            actual = adapter.observation(packet, index)
            assert actual.shape == (92,)
            np.testing.assert_allclose(actual, expected[agent], atol=1e-6)
            from octane.observations import ACTIONS, encode

            np.testing.assert_allclose(
                encode(index, adapter.state(packet), ACTIONS[7]),
                encode(agent, state, ACTIONS[7]),
                atol=1e-6,
            )
    finally:
        env.close()


def test_pad_mapping_and_unsupported_layout():
    f = field()
    f.boost_pads.reverse()
    a = PacketAdapter(f)
    np.testing.assert_array_equal(a.pad_order, np.arange(33, -1, -1))
    f.boost_pads.pop()
    with pytest.raises(ValueError, match="34 boost"):
        PacketAdapter(f)


def test_rlbot_pad_heights_and_shuffled_timers():
    # Actor heights documented by RLBot's useful-game-values page differ from
    # RLGym's pickup heights; the timers must still reach their training slots.
    f = field()
    for p in f.boost_pads:
        p.location.z = 8.0 if p.location.z == 73 else 0.082
    f.boost_pads[27].location.y = 3308  # RLGym has 3310 for this pad.
    order = np.random.default_rng(123).permutation(34)
    f.boost_pads = [f.boost_pads[i] for i in order]
    a = PacketAdapter(f)
    env = build_env()
    try:
        env.reset()
        packet = from_state(env.state)
        packet.boost_pads = [NS(is_active=False, timer=float(i + 1) / 10) for i in order]
        np.testing.assert_allclose(a.state(packet).boost_pad_timers, np.arange(1, 35) / 10)
    finally:
        env.close()


@pytest.mark.parametrize("problem", ["moved", "duplicate", "nonfinite"])
def test_rejects_invalid_pad_coordinates(problem):
    f = field()
    if problem == "moved":
        f.boost_pads[0].location.x += 50
    elif problem == "duplicate":
        f.boost_pads[0] = f.boost_pads[1]
    else:
        f.boost_pads[0].location.x = float("nan")
    with pytest.raises(ValueError, match="Arena boost layout"):
        PacketAdapter(f)


def test_jump_demo_and_handbrake_fields():
    env = build_env()
    try:
        env.reset()
        packet = from_state(env.state)
        a = PacketAdapter(field())
        a.state(packet)
        p = packet.players[0]
        p.air_state = 4
        p.has_jumped = True
        p.dodge_timeout = 0.75
        p.last_input.handbrake = True
        p.last_input.boost = True
        p.demolished_timeout = 2.2
        packet.match_info.seconds_elapsed = 0.1
        c = a.state(packet).cars[0]
        assert c.air_time_since_jump == pytest.approx(0.5)
        assert c.can_flip
        assert c.handbrake == pytest.approx(0.5)
        assert c.demo_respawn_timer == pytest.approx(2.2)
        assert c.is_boosting
        p.last_input.jump = True
        p.has_dodged = True
        p.dodge_elapsed = 0.2
        c = a.state(packet).cars[0]
        assert not c.can_flip
        assert c.is_flipping
        p.air_state = 0
        p.has_jumped = p.has_dodged = False
        assert a.state(packet).cars[0].air_time_since_jump == 0
        packet.players.pop()
        with pytest.raises(ValueError, match="one car per team"):
            a.state(packet)
    finally:
        env.close()


def test_action_clock_skipped_duplicate_reset_frames():
    clock = ActionClock()
    assert clock.due(100)
    assert not clock.due(100)
    assert not clock.due(107)
    assert clock.due(108)
    assert clock.due(120)
    assert not clock.due(121)
    assert clock.due(0)
    clock.reset()
    assert clock.due(2)
