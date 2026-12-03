"""Octane's RLBot v5 entry point (launched by RLBotServer)."""

import json
from pathlib import Path

from rlbot.flat import ControllerState, MatchPhase
from rlbot.managers import Bot
from rlgym.rocket_league.action_parsers import LookupTableAction

from octane.opponents import BallChaser
from octane.policy import SavedPolicy
from octane.rlbot_adapter import ActionClock, PacketAdapter


class OctaneBot(Bot):
    def initialize(self):
        selection = json.loads((Path(__file__).parent / "selected_policy.json").read_text())
        self.scripted = selection.get("mode") == "scripted"
        self.policy = BallChaser() if self.scripted else SavedPolicy(selection["checkpoint"])
        self.adapter = PacketAdapter(self.field_info)
        self.clock = ActionClock()
        self.actions = LookupTableAction.make_lookup_table()
        self.controls = ControllerState()
        self.failed = False
        if self.scripted:
            self.logger.info("Loaded scripted ball_chaser_v1 (no trained checkpoint)")
        else:
            self.logger.info("Loaded Octane checkpoint %s", self.policy.checkpoint)

    def get_output(self, packet):
        if self.failed:
            return ControllerState()
        if packet.match_info.match_phase not in (MatchPhase.Kickoff, MatchPhase.Active):
            self.clock.reset()
            self.adapter.reset()
            reset = getattr(self.policy, "reset", None)
            if reset is not None:
                reset()
            self.controls = ControllerState()
            return self.controls
        try:
            # Update state at packet frequency, even while holding an action.
            state = self.adapter.state(packet)
            if packet.players[self.index].demolished_timeout > 0:
                self.clock.reset()
                self.controls = ControllerState()
            elif self.clock.due(packet.match_info.frame_num):
                observation = (
                    None
                    if self.scripted
                    else self.adapter.builder.build_obs([self.index], state, {})[self.index]
                )
                choice = int(self.policy.action(self.index, state, observation)[0])
                a = self.actions[choice]
                self.controls = ControllerState(
                    throttle=float(a[0]),
                    steer=float(a[1]),
                    pitch=float(a[2]),
                    yaw=float(a[3]),
                    roll=float(a[4]),
                    jump=bool(a[5]),
                    boost=bool(a[6]),
                    handbrake=bool(a[7]),
                )
            return self.controls
        except Exception:
            self.logger.exception("Octane stopped: unsupported packet or policy failure")
            self.failed = True
            return ControllerState()


if __name__ == "__main__":
    OctaneBot("robert-teal/octane").run()
