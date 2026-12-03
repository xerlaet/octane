"""Campaign recovery keeps the original wall deadline across process restarts."""

import hashlib
import json
import sys
from datetime import UTC, datetime, timedelta

import pytest

from octane import overnight


def campaign(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "PPO_POLICY.pt").write_bytes(b"source policy")
    plan = {
        "source": {
            "checkpoint": str(source),
            "sha256": hashlib.sha256(b"source policy").hexdigest(),
        },
        "config": {"minutes": 480, "reserve_minutes": 15, "namespace": 9876},
        "output": str(tmp_path / "run"),
        "results": str(tmp_path / "results"),
        "started_utc": (datetime.now(UTC) - timedelta(minutes=30)).isoformat(),
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return path, plan


def test_resume_subtracts_elapsed_time_and_uses_new_output(tmp_path, monkeypatch):
    path, plan = campaign(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["overnight", "--plan", str(path), "--run", "--resume", str(tmp_path / "recovery")],
    )
    monkeypatch.setattr(
        overnight, "verified_recovery", lambda _: {"settings": {"validation_namespace": 9876}}
    )
    calls = []
    monkeypatch.setattr(overnight.subprocess, "run", lambda cmd, **_: calls.append(cmd))
    overnight.main()
    assert len(calls) == 1
    cmd = calls[0]
    assert "--resume" in cmd and "--initialize" not in cmd
    assert 449 < float(cmd[cmd.index("--minutes") + 1]) <= 450
    assert cmd[cmd.index("--output") + 1].startswith(plan["output"] + "-resume-")
    assert json.loads(path.read_text())["started_utc"] == plan["started_utc"]


def test_campaign_rejects_duplicate_fresh_launch_and_expired_recovery(tmp_path, monkeypatch):
    path, plan = campaign(tmp_path)
    monkeypatch.setattr(sys, "argv", ["overnight", "--plan", str(path), "--run"])
    with pytest.raises(SystemExit):
        overnight.main()
    plan["started_utc"] = (datetime.now(UTC) - timedelta(hours=8)).isoformat()
    path.write_text(json.dumps(plan))
    monkeypatch.setattr(
        sys,
        "argv",
        ["overnight", "--plan", str(path), "--run", "--resume", str(tmp_path / "recovery")],
    )
    monkeypatch.setattr(
        overnight, "verified_recovery", lambda _: {"settings": {"validation_namespace": 9876}}
    )
    with pytest.raises(SystemExit):
        overnight.main()


def test_command_emits_boolean_guard_flag_without_boolean_value():
    plan = {
        "source": {"checkpoint": "/source"},
        "output": "/run",
        "results": "/results",
        "config": {"minutes": 480, "jump_validation": True, "defer_final": False},
    }
    cmd = overnight.command(plan)
    assert cmd[-1] == "--jump-validation"
    assert "True" not in cmd and "False" not in cmd and "--defer-final" not in cmd


def test_command_expands_anchor_list_to_individual_cli_arguments():
    plan = {
        "source": {"checkpoint": "/source"},
        "output": "/run",
        "results": "/results",
        "config": {
            "league_anchors": ["/anchor one.json", "/anchor-two.json"],
            "jump_validation": True,
        },
    }
    cmd = overnight.command(plan)
    i = cmd.index("--league-anchors")
    assert cmd[i + 1 :] == ["/anchor one.json", "/anchor-two.json", "--jump-validation"]


@pytest.mark.parametrize(
    "profile,guard", [("shooting_v1", False), ("jump_shot_v1", True), ("jump_shot_varied_v1", True)]
)
def test_preparing_jump_profiles_enables_retention_guard(tmp_path, monkeypatch, profile, guard):
    source = tmp_path / "source"
    source.mkdir()
    (source / "PPO_POLICY.pt").write_bytes(b"policy")
    selection = {
        "checkpoint": str(source),
        "sha256": hashlib.sha256(b"policy").hexdigest(),
        "frozen_before_final": True,
    }
    pilots = tmp_path / "pilots"
    pilots.mkdir()
    (pilots / "summary.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "interception_promoted": False,
                "selections": {"ground": selection},
                "recommended_profile": "shooting_v1",
                "interception_gate": {},
            }
        )
    )
    plan = tmp_path / "plan.json"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "overnight",
            "--prepare",
            "--plan",
            str(plan),
            "--pilots",
            str(pilots),
            "--profile",
            profile,
        ],
    )
    overnight.main()
    assert json.loads(plan.read_text())["config"]["jump_validation"] is guard
