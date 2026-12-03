"""Protect matched exposure and assessment identities in the curriculum comparison."""

import pytest

from octane.curriculum_experiment import arm_command, verify_matches


@pytest.mark.parametrize("rehearsal", [False, True])
def test_arm_commands_change_only_treatment_and_output_paths(rehearsal):
    plan = {
        "output": "/tmp/study",
        "results": "/tmp/results",
        "source": {"checkpoint": "/tmp/source"},
        "seed": 116101,
        "namespace": 2026122000,
        "device": "cuda",
        "workers": 64,
        "rollout": 32768,
        "arms": {"control": 0.1, "more_drills": 0.25},
        "joint_transitions_each": 335544320,
        "arm_minutes": 150,
        "validation": [None] * 36,
        "final": [None] * 72,
        "validation_seconds": 180,
        "final_seconds": 300,
        "league_anchors": {"/tmp/anchor": {}},
    }
    if rehearsal:
        plan["arms"] = {"control": 0.1, "rehearsal": 0.1}
        plan["rehearsal"] = {"data": "/tmp/reference.npz", "coefficient": 0.1}
    control, candidate = [arm_command(plan, name) for name in plan["arms"]]
    differences = [(a, b) for a, b in zip(control, candidate, strict=True) if a != b]
    name = "rehearsal" if rehearsal else "more_drills"
    assert differences == [
        ("/tmp/study/control", f"/tmp/study/{name}"),
        ("/tmp/results/control", f"/tmp/results/{name}"),
        ("0.0", "0.1") if rehearsal else ("0.1", "0.25"),
    ]
    assert control[control.index("--max-transitions") + 1] == "335544320"
    assert "--defer-final" in control


def test_assessment_requires_complete_matching_identities():
    entries = [{"opponent": "current_best", "match": 0, "seed": 7, "policy_team": 0}]
    result = {"complete": True, "matches": [{**entries[0], "goals_for": 2}]}
    verify_matches(result, entries)
    result["matches"][0]["policy_team"] = 1
    with pytest.raises(ValueError, match="identity"):
        verify_matches(result, entries)
    result["complete"] = False
    with pytest.raises(ValueError, match="Incomplete"):
        verify_matches(result, entries)
