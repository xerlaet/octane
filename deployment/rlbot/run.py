"""Select an existing policy by validation provenance, preflight, then launch RLBot."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import monotonic, sleep

from install_server import SHA256
from rlbot import flat
from rlbot.config import load_match_config
from rlbot.managers import MatchManager

from octane.opponents import BallChaser
from octane.policy import SavedPolicy

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def select_policy(condition, seed):
    frozen = json.loads((ROOT / "results/reward-study/frozen_selection.json").read_text())
    candidates = [r for r in frozen["selected"] if r["condition"] == condition]
    if seed is not None:
        candidates = [r for r in candidates if r["training_seed"] == seed]
    if not candidates:
        raise ValueError("No frozen policy matches that condition/seed")
    chosen = max(
        candidates,
        key=lambda r: (
            r["validation_win_rate"],
            r["validation_goal_difference"],
            -r["training_seed"],
        ),
    )
    checkpoint = Path(chosen["checkpoint"])
    actual = hashlib.sha256((checkpoint / "PPO_POLICY.pt").read_bytes()).hexdigest()
    if actual != chosen["sha256"]:
        raise ValueError("Checkpoint SHA-256 does not match frozen selection")
    SavedPolicy(checkpoint)  # Validate architecture, metadata and finite weights before launch.
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    controller = parser.add_mutually_exclusive_group()
    controller.add_argument("--condition", choices=["simple", "shaped"], default="shaped")
    controller.add_argument(
        "--scripted",
        action="store_true",
        help="Run the evaluation ball chaser without a checkpoint",
    )
    controller.add_argument("--checkpoint", type=Path, help="Load an explicit checkpoint")
    controller.add_argument("--selection", type=Path, help="Load a development selection.json")
    parser.add_argument("--seed", type=int)
    match_mode = parser.add_mutually_exclusive_group()
    match_mode.add_argument(
        "--play", action="store_true", help="Play against Octane instead of spectating"
    )
    match_mode.add_argument(
        "--self-play", action="store_true", help="Watch two copies of the selected policy"
    )
    parser.add_argument(
        "--check", action="store_true", help="Validate policy and configs without launching"
    )
    parser.add_argument(
        "--timeout", type=float, default=180, help="Seconds to wait for game packets"
    )
    parser.add_argument(
        "--server", type=Path, default=HERE / "bin/RLBotServer", help="RLBotServer binary"
    )
    args = parser.parse_args()
    if (args.scripted or args.checkpoint or args.selection) and args.seed is not None:
        parser.error("--seed only selects a frozen study model")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if not args.server.is_file() or not os.access(args.server, os.X_OK):
        parser.error("Missing executable RLBotServer; run deployment/rlbot/install_server.py first")
    if args.server.resolve() == (HERE / "bin/RLBotServer").resolve():
        if hashlib.sha256(args.server.read_bytes()).hexdigest() != SHA256:
            parser.error("RLBotServer checksum differs from the pinned official release")
    if args.scripted:
        BallChaser()  # Check the shared action table without accessing any model weights.
        chosen = {"mode": "scripted", "controller": "ball_chaser_v1"}
    elif args.selection:
        chosen = json.loads(args.selection.read_text())
        checkpoint = Path(chosen["checkpoint"]).resolve()
        if (
            hashlib.sha256((checkpoint / "PPO_POLICY.pt").read_bytes()).hexdigest()
            != chosen["sha256"]
        ):
            parser.error("Selected checkpoint SHA-256 mismatch")
        SavedPolicy(checkpoint)
    elif args.checkpoint:
        checkpoint = args.checkpoint.resolve()
        SavedPolicy(checkpoint)
        chosen = {
            "checkpoint": str(checkpoint),
            "sha256": hashlib.sha256((checkpoint / "PPO_POLICY.pt").read_bytes()).hexdigest(),
        }
    else:
        chosen = select_policy(args.condition, args.seed)
    if args.play:
        config_name = "play.toml"
    elif args.self_play:
        config_name = "self_play.toml"
    else:
        config_name = "rlbot.toml"
    config = HERE / config_name
    load_match_config(config)
    if args.scripted:
        print("Octane scripted ball_chaser_v1 (no trained checkpoint)", flush=True)
    elif args.checkpoint or args.selection:
        print(f"Octane explicit checkpoint: {chosen['checkpoint']}", flush=True)
    else:
        print(
            f"Octane {chosen['condition']} seed {chosen['training_seed']}: {chosen['checkpoint']}",
            flush=True,
        )
    if args.check:
        if args.scripted:
            print("Server file, scripted controller and RLBot match configuration passed.")
        else:
            print(
                "Server file, checkpoint hash, CPU model loading and RLBot match configuration passed."
            )
        return
    (HERE / "selected_policy.json").write_text(json.dumps(chosen, indent=2) + "\n")
    # Electron-hosted shells set this for Node tools; Heroic needs Electron mode.
    os.environ.pop("ELECTRON_RUN_AS_NODE", None)
    manager = MatchManager(args.server)
    try:
        manager.start_match(config, wait_for_start=False)
        deadline = monotonic() + args.timeout
        while manager.packet is None:
            if monotonic() > deadline:
                raise TimeoutError("No game packets: check Heroic launch and RLBotServer logs")
            sleep(0.1)
        print("Rocket League connected. Ctrl-C stops RLBot.", flush=True)
        while (
            manager.rlbot_interface.is_connected
            and manager.packet.match_info.match_phase != flat.MatchPhase.Ended
        ):
            sleep(0.1)
    finally:
        manager.shut_down()


if __name__ == "__main__":
    main()
