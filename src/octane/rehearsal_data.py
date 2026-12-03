"""Freeze source-policy probabilities on training-only ground/jump trajectories."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from octane.development import inference, make_actor, write_json
from octane.native_env import NativeEnvPool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=126001)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new dataset path")
    torch.set_num_threads(1)
    source = json.loads(args.selection.read_text())
    checkpoint = Path(source["checkpoint"])
    if hashlib.sha256((checkpoint / "PPO_POLICY.pt").read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError("Source checksum mismatch")
    actor = make_actor("cpu")
    actor.load_state_dict(
        torch.load(checkpoint / "PPO_POLICY.pt", map_location="cpu", weights_only=True)
    )
    actor.eval()
    observations, categories = [], []
    rng = np.random.default_rng(args.seed)
    profiles = ["shooting_v1", "jump_shot_v1", "jump_shot_varied_v1"]
    for category, profile in enumerate(profiles):
        pool = NativeEnvPool(
            16, args.seed + category, threads=2, start_profile=profile, drill_fraction=1
        )
        rows = []
        try:
            pool.reset_all(2)
            for _ in range(512):
                selected = (
                    pool.observations
                    if category == 0
                    else pool.observations[2 * np.arange(16) + pool.interception_teams]
                )
                rows.append(selected.copy())
                # Both cars use the preserved network; no expert jump labels/actions.
                pool.step_batch(inference(actor, pool.observations, "cpu"), 2)
        finally:
            pool.close()
        rows = np.concatenate(rows)
        rows = rows[rng.choice(len(rows), 4096, replace=False)]
        observations.append(rows)
        categories.extend([category] * len(rows))
    observations = np.concatenate(observations).astype(np.float32)
    categories = np.asarray(categories)
    order = rng.permutation(len(observations))
    observations, categories = observations[order], categories[order]
    with torch.no_grad():
        probabilities = torch.cat(
            [actor(chunk).softmax(-1) for chunk in torch.as_tensor(observations).split(1024)]
        ).numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, observations=observations, probabilities=probabilities, categories=categories
    )
    write_json(
        args.output.with_suffix(".json"),
        {
            "source": source,
            "seed": args.seed,
            "profiles": profiles,
            "samples_per_profile": 4096,
            "samples": len(observations),
            "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
            "purpose": (
                "Training-only fixed source distribution; no validation/final starts or "
                "scripted action targets"
            ),
        },
    )
    print(f"Saved {len(observations)} source-policy rehearsal observations", flush=True)


if __name__ == "__main__":
    main()
