"""Portable top-down match playback, with no game or server required."""

import json
from pathlib import Path


class ReplayRecorder:
    def __init__(self, policy_team):
        self.policy_team = policy_team
        self.frames = []

    def __call__(self, state, elapsed_seconds, scores):
        self.frames.append(
            {
                "t": round(elapsed_seconds, 5),
                "score": list(scores),
                "ball": state.ball.position.round(2).tolist(),
                "cars": [
                    {
                        "team": car.team_num,
                        "pos": car.physics.position.round(2).tolist(),
                        "forward": car.physics.forward.round(4).tolist(),
                        "boost": round(float(car.boost_amount), 1),
                    }
                    for car in state.cars.values()
                ],
            }
        )

    def save(self, path, metadata):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        replay = {"metadata": metadata, "policy_team": self.policy_team, "frames": self.frames}
        payload = json.dumps(replay, separators=(",", ":"), allow_nan=False)
        path.with_suffix(".json").write_text(payload + "\n")
        # Prevent embedded JSON text from closing a script element.
        payload = payload.replace("<", "\\u003c")
        template = Path(__file__).with_name("replay_viewer.html").read_text()
        path.with_suffix(".html").write_text(template.replace("__REPLAY_DATA__", payload))
