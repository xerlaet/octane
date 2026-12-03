"""Continuation validation merges before final access; consumed schedules are guarded."""

import hashlib
import json
import time

import pytest

from octane import aerial_ppo


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(tmp_path):
    root, results = tmp_path / "run", tmp_path / "results"
    roots = [root / "training", root / "resumed-training"]
    source = tmp_path / "source"
    source.mkdir()
    (source / "PPO_POLICY.pt").write_bytes(b"source")
    candidates = []
    for folder in roots:
        candidate = folder / "checkpoints" / "candidate"
        candidate.mkdir(parents=True)
        (candidate / "PPO_POLICY.pt").write_bytes(b"same candidate")
        candidates.append(candidate)
        write(
            folder / "metadata.json",
            {
                "final_accessed": False,
                "validation": [1],
                "final_schedule": [2],
                "opponent_checkpoints": {},
                "old_checkpoint": {"checkpoint": "old"},
            },
        )
        write(folder / "summary.json", {"progress": {"training_seconds": 1200}})
        write(results / folder.name / "metadata.json", {})

    def match(path, wins=18):
        return {
            "checkpoint": str(path),
            "complete": True,
            "summary": {"wins": wins, "win_rate": wins / 24, "average_goal_difference": 3},
            "matches": [],
        }

    write(roots[0] / "validation-baseline.json", match(source, 17))
    for folder, candidate in zip(roots, candidates, strict=True):
        write(folder / "validation-1.json", match(candidate))
    plan = {
        "baseline": {"checkpoint": str(source), "sha256": hashlib.sha256(b"source").hexdigest()},
        "candidate_gate": "declared gate",
        "ranking": "declared ranking",
        **{k: [] for k in ["validation_air", "validation_ground", "final_air", "final_ground"]},
    }
    write(results / "plan.json", plan)
    return root, results, roots, source, candidates, plan, match


def test_merges_deduplicates_and_freezes_before_marking_all_roots(tmp_path, monkeypatch):
    root, results, roots, source, candidates, plan, match = fixture(tmp_path)
    calls = []

    def air(path, _):
        calls.append(str(path))
        return {
            "summary": {
                "airborne_success_rate": 1,
                "goals_after_airborne_contact": 16,
                "trials": 16,
                "airborne_contacts": 16,
            }
        }

    monkeypatch.setattr(aerial_ppo, "evaluate_air", air)
    monkeypatch.setattr(aerial_ppo, "evaluate_ground", lambda *_: {"summary": {"goals": 24}})

    def final(path, *args, **kwargs):
        assert json.loads((results / "selection.json").read_text())["frozen_before_final"]
        assert all(json.loads((p / "metadata.json").read_text())["final_accessed"] for p in roots)
        return match(path)

    monkeypatch.setattr(aerial_ppo, "evaluate", final)
    aerial_ppo.assess(root, results, roots, plan, time.monotonic() + 300, time.monotonic())
    selected = json.loads((results / "selection.json").read_text())
    assert selected["checkpoint"] == str(candidates[0])
    assert len(json.loads((results / "validation_candidates.json").read_text())) == 1
    assert str(candidates[1]) not in calls
    assert json.loads((results / "summary.json").read_text())["status"] == "complete"


@pytest.mark.parametrize("reason", ["consumed", "changed_schedule"])
def test_rejects_consumed_or_mismatched_continuation_before_assessment(tmp_path, reason):
    root, results, roots, _, _, plan, _ = fixture(tmp_path)
    m = json.loads((roots[1] / "metadata.json").read_text())
    if reason == "consumed":
        m["final_accessed"] = True
    else:
        m["final_schedule"] = [999]
    write(roots[1] / "metadata.json", m)
    with pytest.raises(ValueError):
        aerial_ppo.assess(root, results, roots, plan, time.monotonic() + 300, time.monotonic())
    assert not (results / "assessment_plan.json").exists()
