import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from octane.analysis import aggregate
from octane.experiment import checkpoint_schedule
from octane.finalize import select_checkpoints, summarize_seeds
from octane.replay import ReplayRecorder


def test_checkpoint_selection_includes_untrained_and_requested_budgets():
    paths = [Path(str(s)) for s in (0, 100002, 500004, 1000006)]
    assert checkpoint_schedule(paths, [0.1, 0.5, 1], 1000000) == paths
    with pytest.raises(ValueError, match="Missing checkpoint"):
        checkpoint_schedule(paths[:-1], [1], 1000000)


def test_seed_uncertainty_is_across_training_seeds():
    rows = [
        {
            "condition": "simple",
            "training_seed": seed,
            "timesteps": 1000,
            "win_rate": win,
            "average_goal_difference": gd,
        }
        for seed, win, gd in [(42, 0.2, -1), (43, 0.6, 1)]
    ]
    result = aggregate(rows)[0]
    assert result["training_seeds"] == 2
    assert result["win_rate_mean"] == pytest.approx(0.4)
    assert result["win_rate_std"] == pytest.approx(np.std([0.2, 0.6], ddof=1))
    assert aggregate(rows[:1])[0]["win_rate_std"] is None
    with pytest.raises(ValueError, match="Duplicate"):
        aggregate(rows + rows[:1])


def test_standalone_replay_copies_score_and_escapes_html(tmp_path):
    recorder = ReplayRecorder(0)
    state = SimpleNamespace(ball=SimpleNamespace(position=np.zeros(3)), cars={})
    scores = [1, 0]
    recorder(state, 1.5, scores)
    scores[0] = 99
    recorder.save(tmp_path / "match", {"label": "</script><script>alert(1)</script>"})
    data = json.loads((tmp_path / "match.json").read_text())
    assert data["frames"][0]["score"] == [1, 0]
    assert data["frames"][0]["t"] == 1.5
    html = (tmp_path / "match.html").read_text()
    assert "__REPLAY_DATA__" not in html
    assert "</script><script>alert(1)" not in html
    assert "requestAnimationFrame" in html


def test_selection_uses_trained_validation_checkpoints_with_fixed_tie_break():
    jobs = []
    for condition in ("simple", "shaped"):
        for seed in (101, 102, 103):
            jobs.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "evaluations": [
                        {"checkpoint": "/run/0", "win_rate": 1.0, "average_goal_difference": 100},
                        {"checkpoint": "/run/1000", "win_rate": 0.5, "average_goal_difference": 1},
                        {"checkpoint": "/run/2000", "win_rate": 0.5, "average_goal_difference": 1},
                    ],
                }
            )
    assert all(r["checkpoint"] == "/run/1000" for r in select_checkpoints({"jobs": jobs}))
    with pytest.raises(ValueError, match="three unique seeds"):
        select_checkpoints({"jobs": jobs[:2]})


def test_final_summary_preserves_seed_as_uncertainty_unit():
    rows = [
        {"condition": condition, "win_rate": value, "average_goal_difference": value}
        for condition in ("simple", "shaped")
        for value in (0.0, 0.5, 1.0)
    ]
    result = summarize_seeds(rows)
    assert result["simple"]["training_seeds"] == 3
    assert result["simple"]["win_rate_std"] == 0.5
