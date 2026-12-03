"""Repeated, bounded collection-only comparisons using the actual neural policy."""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from octane.development import inference, make_actor, make_pool, write_json
from octane.observations import ACTION_SHA256, OBSERVATION_VERSION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--backends", nargs="+", choices=("python", "native"), default=["python", "native"]
    )
    parser.add_argument("--workers", nargs="+", type=int, default=[12, 32, 64])
    parser.add_argument("--devices", nargs="+", choices=("cpu", "cuda"), default=["cpu"])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=73102)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    if min(args.workers + [args.threads, args.repeats, args.seconds]) <= 0:
        parser.error("Use positive sizes and durations")
    if "cuda" in args.devices and not torch.cuda.is_available():
        parser.error("CUDA unavailable; check host driver visibility")
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    actor = make_actor()
    weights = {k: v.clone() for k, v in actor.state_dict().items()}
    metadata = {
        "seed": args.seed,
        "seconds_per_sample": args.seconds,
        "repeats": args.repeats,
        "workers": args.workers,
        "devices": args.devices,
        "backends": args.backends,
        "sim_threads": args.threads,
        "torch_threads": 1,
        "warmup_vector_steps": 30,
        "model": [103, 512, 512, 256, 90],
        "policy": "identical random weights; deterministic argmax",
        "observation_version": OBSERVATION_VERSION,
        "action_sha256": ACTION_SHA256,
        "action_repeat": 8,
        "rlbot_delay": True,
        "stage": 0,
        "count": "joint transitions (both cars), not learner-only transitions",
        "timed_work": (
            "neural inference + pool.step (observations, rewards, teachers, resets, IPC where used)"
        ),
        "excluded": "startup, optimizer/GAE/rollout-storage, evaluation",
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cuda_device": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "torch": torch.__version__,
    }
    if "native" in args.backends:
        from octane.native_env import build_info

        metadata["native_build"] = build_info()
    write_json(args.output / "protocol.json", metadata)
    samples = []
    # Interleave backends within each size/device/repeat to reduce order bias.
    for workers in args.workers:
        for device in args.devices:
            actor = make_actor(device)
            actor.load_state_dict(weights)
            for repeat in range(args.repeats):
                backends = args.backends if repeat % 2 == 0 else args.backends[::-1]
                for backend in backends:
                    start = time.monotonic()
                    pool = make_pool(workers, args.seed, backend, args.threads)
                    startup = time.monotonic() - start
                    try:
                        for _ in range(30):
                            pool.step(inference(actor, pool.observations, device), 0)
                        start = time.monotonic()
                        steps = resets = 0
                        while time.monotonic() - start < args.seconds:
                            outputs = pool.step(inference(actor, pool.observations, device), 0)
                            steps += 1
                            resets += sum(o[4] for o in outputs)
                        elapsed = time.monotonic() - start
                        row = {
                            "backend": backend,
                            "workers": workers,
                            "device": device,
                            "repeat": repeat,
                            "vector_steps": steps,
                            "resets": resets,
                            "elapsed": elapsed,
                            "startup_seconds": startup,
                            "joint_transitions": steps * workers * 2,
                            "transitions_per_second": steps * workers * 2 / elapsed,
                        }
                        samples.append(row)
                        print(json.dumps(row), flush=True)
                        write_json(args.output / "samples.json", samples)
                    finally:
                        pool.close()
    summary = []
    for backend in args.backends:
        for workers in args.workers:
            for device in args.devices:
                rates = [
                    r["transitions_per_second"]
                    for r in samples
                    if (r["backend"], r["workers"], r["device"]) == (backend, workers, device)
                ]
                summary.append(
                    {
                        "backend": backend,
                        "workers": workers,
                        "device": device,
                        "median_sps": float(np.median(rates)),
                        "min_sps": min(rates),
                        "max_sps": max(rates),
                    }
                )
    write_json(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
