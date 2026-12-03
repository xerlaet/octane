from types import SimpleNamespace

import numpy as np
import pytest

from octane.environment import build_env
from octane.evaluate import play_match, schedule, summarize
from octane.opponents import BallChaser


class ClockEnv:
    """Script goals on a physics clock that persists across kickoffs."""

    def __init__(self, goals):
        self.goals = goals
        self.steps = 0
        self.resets = 0
        self.state = SimpleNamespace(
            cars={"blue": SimpleNamespace(team_num=0), "orange": SimpleNamespace(team_num=1)},
            goal_scored=False,
            scoring_team=None,
        )

    def reset(self):
        self.resets += 1
        self.state.goal_scored = False
        return {"blue": np.zeros(1), "orange": np.zeros(1)}

    def step(self, actions):
        self.steps += 1
        self.state.goal_scored = self.steps in self.goals
        self.state.scoring_team = self.goals.get(self.steps)
        done = {agent: self.state.goal_scored for agent in actions}
        return {a: np.zeros(1) for a in actions}, {}, done, {a: False for a in actions}


class Idle:
    def action(self, *args):
        return np.array([0])


def test_clock_survives_goals_and_scores_final_tick():
    env = ClockEnv({2: 0, 5: 1, 15: 0})
    recorded = []
    result = play_match(
        env,
        Idle(),
        Idle(),
        42,
        0,
        1,
        observer=lambda state, seconds, scores: recorded.append((seconds, list(scores))),
    )
    assert env.steps == 15
    assert env.resets == 3
    assert (result["goals_for"], result["goals_against"], result["outcome"]) == (2, 1, "win")
    assert result["simulated_seconds"] == 1
    assert recorded[0] == (0, [0, 0])
    assert recorded[-1] == (1, [2, 1])


def test_bounded_overtime_stops_at_first_goal_and_scores_from_orange():
    env = ClockEnv({3: 0, 9: 1, 17: 1})
    result = play_match(env, Idle(), Idle(), 42, 1, 1, 2)
    assert env.steps == 17
    assert result["overtime_played"]
    assert result["outcome"] == "win"


def test_overtime_cap_and_regulation_draw():
    env = ClockEnv({})
    result = play_match(env, Idle(), Idle(), 42, 0, 1, 1)
    assert result["outcome"] == "draw"
    assert env.steps == 30
    assert summarize([result])["win_rate"] == 0
    assert summarize([result])["draws"] == 1
    assert summarize([result])["losses"] == 0


def test_schedule_is_repeatable_paired_and_split_specific():
    rows = schedule(4, 42, "validation")
    assert rows == schedule(4, 42, "validation")
    assert rows[0]["seed"] == rows[1]["seed"]
    assert [r["policy_team"] for r in rows] == [0, 1, 0, 1]
    assert {r["seed"] for r in rows}.isdisjoint(r["seed"] for r in schedule(4, 42, "test"))


def test_ball_chaser_steers_in_local_frame():
    chaser = BallChaser()
    state = SimpleNamespace(
        ball=SimpleNamespace(position=np.array([100, 100, 0])),
        cars={
            0: SimpleNamespace(
                physics=SimpleNamespace(position=np.zeros(3), forward=np.array([1, 0, 0]))
            )
        },
    )
    control = chaser.lookup[chaser.action(0, state, None)[0]]
    assert control[0] == 1 and control[1] == 1 and control[5] == 0


def test_real_match_and_seed_reproducibility():
    env = build_env(evaluation=True)
    try:
        first = play_match(env, BallChaser(), BallChaser(), 321, 0, 2)
        second = play_match(env, BallChaser(), BallChaser(), 321, 0, 2)
        assert first == second
        assert first["simulated_seconds"] == 2
        assert env.truncation_cond is None
    finally:
        env.close()


@pytest.mark.parametrize("seconds", [0, -1, float("nan"), float("inf")])
def test_invalid_duration(seconds):
    with pytest.raises(ValueError):
        play_match(ClockEnv({}), Idle(), Idle(), 42, 0, seconds)
