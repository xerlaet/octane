"""Installed RLBot v5 integration checks. Never connect to or launch the game."""

import numpy as np
import pytest
from bot import OctaneBot
from rlbot import flat
from rlgym.rocket_league.action_parsers import LookupTableAction
from rlgym.rocket_league.common_values import BOOST_LOCATIONS
from run import HERE, select_policy

from octane.environment import build_env
from octane.policy import SavedPolicy
from octane.rlbot_adapter import ActionClock, PacketAdapter


def v(a):
    return flat.Vector3(*map(float, a))


def ph(p):
    return flat.Physics(
        v(p.position),
        flat.Rotator(*map(float, p.euler_angles)),
        v(p.linear_velocity),
        v(p.angular_velocity),
    )


def make_bot_and_packet():
    env = build_env()
    try:
        env.reset()
        state = env.state
        # Use RLBot actor heights, not the simulator's pickup-volume heights.
        field = flat.FieldInfo(
            boost_pads=[
                flat.BoostPad(v((x, y, 8.0 if z == 73 else 0.082)), z == 73)
                for x, y, z in BOOST_LOCATIONS
            ]
        )
        packet = flat.GamePacket(
            players=[
                flat.PlayerInfo(
                    physics=ph(c.physics),
                    team=c.team_num,
                    boost=c.boost_amount,
                    air_state=flat.AirState.OnGround,
                    demolished_timeout=-1,
                    last_input=flat.ControllerState(),
                )
                for c in state.cars.values()
            ],
            balls=[flat.BallInfo(physics=ph(state.ball))],
            boost_pads=[flat.BoostPadState(True, 0) for _ in BOOST_LOCATIONS],
            match_info=flat.MatchInfo(frame_num=100, match_phase=flat.MatchPhase.Active),
        )
        bot = OctaneBot.__new__(OctaneBot)  # No socket connection or process launch.
        bot.index = 0
        bot.field_info = field
        bot.scripted = False
        bot.adapter = PacketAdapter(field)
        bot.clock = ActionClock()
        bot.actions = LookupTableAction.make_lookup_table()
        bot.controls = flat.ControllerState()
        bot.failed = False
        return bot, packet
    finally:
        env.close()


def update_packet(packet, **info):
    return flat.GamePacket(
        players=packet.players,
        balls=packet.balls,
        boost_pads=packet.boost_pads,
        match_info=flat.MatchInfo(**info),
    )


@pytest.mark.parametrize("condition", ["simple", "shaped"])
def test_frozen_policy_actual_v5_packet(condition):
    bot, packet = make_bot_and_packet()
    chosen = select_policy(condition, None)
    bot.policy = SavedPolicy(chosen["checkpoint"])
    output = bot.get_output(packet)
    assert not bot.failed
    assert isinstance(output, flat.ControllerState)
    assert output.throttle in (-1, 0, 1)
    assert bot.get_output(packet) is output  # Duplicate frame does not infer again.
    packet = update_packet(packet, match_phase=flat.MatchPhase.Replay)
    assert not bot.get_output(packet).boost
    assert bot.clock.next_frame is None
    packet = update_packet(packet, match_phase=flat.MatchPhase.Kickoff)
    assert isinstance(bot.get_output(packet), flat.ControllerState)
    assert not bot.failed


def test_all_90_controls_keep_training_order():
    bot, packet = make_bot_and_packet()

    class Policy:
        choice = 0

        def action(self, *args):
            return np.array([self.choice])

    bot.policy = Policy()
    for i, action in enumerate(bot.actions):
        packet = update_packet(packet, frame_num=100 + i * 8, match_phase=flat.MatchPhase.Active)
        bot.policy.choice = i
        c = bot.get_output(packet)
        np.testing.assert_array_equal(
            [c.throttle, c.steer, c.pitch, c.yaw, c.roll, c.jump, c.boost, c.handbrake], action
        )
    assert not bot.failed


def test_match_configs_and_loadouts():
    from rlbot.config import load_match_config

    for name in ("rlbot.toml", "play.toml", "self_play.toml"):
        config = load_match_config(HERE / name)
        assert len(config.player_configurations) == 2
        assert config.launcher == flat.Launcher.Custom
        assert config.launcher_arg == "heroic"


def test_unsupported_match_neutralizes_previous_controls():
    bot, packet = make_bot_and_packet()
    bot.controls = flat.ControllerState(throttle=1, boost=True)
    packet = flat.GamePacket(
        players=[packet.players[0]],
        balls=packet.balls,
        boost_pads=packet.boost_pads,
        match_info=packet.match_info,
    )
    output = bot.get_output(packet)
    assert bot.failed
    assert output.throttle == 0
    assert not output.boost
    assert not bot.get_output(packet).jump


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("target", [(2000, 0), (1000, 1000), (1000, -1000)])
def test_scripted_chaser_initialization_and_controls(tmp_path, monkeypatch, index, target):
    import bot as bot_module

    (tmp_path / "selected_policy.json").write_text('{"mode": "scripted"}')
    monkeypatch.setattr(bot_module, "Path", lambda _: tmp_path / "bot.py")

    def no_checkpoint(*args):
        pytest.fail("Scripted mode must not load a trained checkpoint")

    monkeypatch.setattr(bot_module, "SavedPolicy", no_checkpoint)
    bot, packet = make_bot_and_packet()
    bot.index = index
    bot.initialize()
    players = list(packet.players)
    players[index] = flat.PlayerInfo(
        physics=flat.Physics(v((0, 0, 17)), flat.Rotator(), v((0, 0, 0)), v((0, 0, 0))),
        team=index,
        boost=100,
        air_state=flat.AirState.OnGround,
        demolished_timeout=-1,
        last_input=flat.ControllerState(),
    )
    packet = flat.GamePacket(
        players=players,
        boost_pads=packet.boost_pads,
        match_info=packet.match_info,
        balls=[
            flat.BallInfo(
                physics=flat.Physics(v((*target, 93)), flat.Rotator(), v((0, 0, 0)), v((0, 0, 0)))
            )
        ],
    )
    controls = bot.get_output(packet)
    assert not bot.failed
    assert controls.throttle == 1
    assert controls.steer == np.sign(target[1])
    assert controls.boost == (target[1] == 0)
    assert not controls.jump


@pytest.mark.parametrize("play", [False, True])
def test_scripted_preflight_without_model_or_launch(monkeypatch, play):
    import run as runner

    def forbidden(*args):
        pytest.fail("Scripted preflight must not select weights or start RLBot")

    monkeypatch.setattr(runner, "select_policy", forbidden)
    monkeypatch.setattr(runner, "MatchManager", forbidden)
    args = ["run.py", "--scripted", "--check"] + (["--play"] if play else [])
    monkeypatch.setattr("sys.argv", args)
    runner.main()


def test_relative_checkpoint_through_actual_rlbot_packet(tmp_path):
    import json

    import torch

    from octane.development import make_actor
    from octane.observations import ACTION_SHA256, OBSERVATION_SIZE, OBSERVATION_VERSION, encode

    actor = make_actor()
    checkpoint = tmp_path / "checkpoints" / "1"
    checkpoint.mkdir(parents=True)
    (tmp_path / "metadata.json").write_text(
        json.dumps(
            {
                "config": {
                    "hidden_sizes": [512, 512, 256],
                    "observation_version": OBSERVATION_VERSION,
                    "observation_size": OBSERVATION_SIZE,
                    "action_sha256": ACTION_SHA256,
                }
            }
        )
    )
    torch.save(actor.state_dict(), checkpoint / "PPO_POLICY.pt")
    bot, packet = make_bot_and_packet()
    bot.policy = SavedPolicy(checkpoint)
    state = bot.adapter.state(packet)
    with torch.inference_mode():
        expected = int(actor(torch.from_numpy(encode(bot.index, state))).argmax())
    controls = bot.get_output(packet)
    assert not bot.failed
    np.testing.assert_array_equal(
        [
            controls.throttle,
            controls.steer,
            controls.pitch,
            controls.yaw,
            controls.roll,
            controls.jump,
            controls.boost,
            controls.handbrake,
        ],
        bot.actions[expected],
    )
    packet = update_packet(packet, match_phase=flat.MatchPhase.Replay)
    bot.get_output(packet)
    assert not bot.policy.previous_actions
