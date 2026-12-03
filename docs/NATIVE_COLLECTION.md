# Native collection

The optional native backend moves RocketSim stepping, `relative_v1` observations,
the eight development reward components, contact/goal diagnostics and scripted
teacher actions into C++. Independent arenas run on OpenMP threads in one process;
one batched Python call replaces the spawned workers' per-step pickled Pipe
messages. Curriculum resets still use the existing Python mutators, with isolated
per-environment RNG streams. Physics was already native in the Python backend.

The Python collector remains available and is the CLI default. Historical study,
evaluation, RLBot and checkpoint formats are unchanged. Native training is enabled
explicitly with `--collector native`; it uses the same actor/critic and PPO code.

## Build

From the repository root, with Python 3.11, a C++20 compiler, Make and OpenMP:

```bash
uv sync --locked --group native
# Keep third-party source outside the repository.
git clone https://github.com/mtheall/RocketSim.git /tmp/octane-rocketsim-source
git -C /tmp/octane-rocketsim-source checkout 2da51b1dac7b8127127613a5ff30e490bdd70dd8
uv run --group native octane-build-native --source /tmp/octane-rocketsim-source --jobs 4
uv run pytest -q tests/test_native.py
```

This is the publisher revision for the installed RocketSim 2.2.1 wheel, recorded
in its [PyPI provenance](https://pypi.org/project/rocketsim/2.2.1/). The build refuses
a different or dirty checkout. Only the optional CMake tool was added to `uv.lock`;
runtime dependencies and the PPO revision are unchanged. Pybind11 headers come
from the existing PyTorch installation; no LibTorch inference integration is used.

The generated extension and `_native_build.json` stay ignored in `src/octane/`;
build intermediates are in `runs/native-build/`. The manifest hashes native sources
and the binary. The loader rejects stale source/binary combinations. Rebuild after
changing native source. No installed upstream package is modified. Default meshes
come from installed RLGym; `OCTANE_MESH_DIR` still overrides their location.

The collector follows the repository's `.clang-format` configuration (clang-format
18). Check formatting with `clang-format --dry-run --Werror native/collector.cpp`.
Formatting changes source hashes too, so rebuild before running native tests.

## Use

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run octane-develop \
  --collector native --sim-threads 8 \
  --output runs/playable-native-NEW --results results/playable-native-NEW \
  --minutes 54 --seed 73106
```

This is a fresh-start example. `octane-develop` retains its original imitation
workflow. Use [octane-practice](PRACTICE.md) to initialize from the working policy
or resume a recovery checkpoint. Use a new seed/output/schedule for a new
experiment and declare its budget.
The native backend's startup benchmark considers 12/32/64/128 arenas using up to
`--sim-threads` simulation threads and CPU/CUDA inference. Arena count differs
from thread count. The Python backend retains the original 4/8/12-worker search.

The training metadata records backend, arena/thread counts and native build hashes;
the source snapshot includes native code. Avoid an expensive frozen-policy forward
pass on rollout steps with no frozen-policy opponents.

## Correctness boundary

Preserved contracts:

- 103 float32 inputs, `relative_v1`, canonical orange orientation and history;
- original 90 actions and action hash; eight physics ticks per action;
- the RLBot-like delay: one tick under prior controls, seven under new controls;
- binding-compatible boost-pad ordering (core order differs), 33.3 boost/second;
- per-episode curriculum stage, reward weights/time scaling and goal threshold;
- goal termination, 30-second no-touch and 60-second episode timeouts;
- terminal observations before automatic resets, distinct reset observations,
  history clearing and timeout bootstrap in the unchanged GAE/PPO code.

`tests/test_native.py` compares all 90 actions and both teams with the original
Python path, stage 0/1/2 starts and one-interval transitions on shared states,
goals in both directions, jumping, low aerial/flip states, demolitions, nonzero
pad timers, no-touch timeout/reset/stage changes, output storage ownership and
invalid inputs. Independent Python encoding/reward/teacher implementations check
native output during a multi-arena rollout. A short on-policy native rollout
exercises actual GAE/PPO updates, checkpoint saving and shared-loader inference.

Do not promise bit-identical long trajectories across independent physics builds:
tiny floating-point differences grow around collisions (observed during testing).
Tests compare transitions from shared states rather than hiding that divergence
with a large trajectory tolerance. Reset RNG streams match Python's mutators;
RocketSim's internal demolition-respawn RNG is not checkpointed or made identical
across backends. The debug reset transport covers the RLGym fields used here; it
is not a full simulator snapshot/continuation facility.

## Measurement

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run octane-benchmark-collection \
  --output results/native-NEW/collection --workers 12 32 64 \
  --devices cpu cuda --threads 8 --seconds 3 --repeats 3
```

The protocol is written before measurements. Samples alternate backend order and
use identical randomly initialized `[512,512,256]` actors, deterministic argmax,
stage-zero starts, reset behavior and teacher diagnostics. Each sample uses 30
warmup vector steps. Startup and optimizer/GAE/rollout storage/evaluation are
excluded. Counts include both cars, including fixed-opponent cars that a real PPO
run would mask. Repeated time windows can have different reset counts because
faster collectors simulate more time. This measures collection, not playing
strength, a training speed multiplier, or a reward/architecture experiment.

Measured CUDA medians (three 3-second samples per configuration; joint transitions/s):

| Arenas | Python processes | Native, 8 threads | Native / Python |
|---|---:|---:|---:|
| 12 | 12,889 | 66,496 | 5.16× |
| 32 | 19,142 | 100,352 | 5.24× |
| 64 | 19,558 | 110,247 | 5.64× |

The best measured native configuration is 8.55× the original 12-worker Python
configuration in this same comparison; that ratio also changes the arena count.
At 64 arenas, native CUDA samples ranged from 103,789 to 120,412 transitions/s.
CPU inference at 64 arenas measured 53,599 versus 16,183 transitions/s (3.31×).
These are collection-only rates. The subsequent [practice run](PRACTICE.md)
measured full-loop throughput and sustained a median 52,839 joint transitions/s
through collection, critic/GAE and PPO over twenty active minutes. The 128-arena candidate used by the development startup search was
not included in this repeated comparison. Root tests briefly overlapped the
initial 12-arena CPU samples; GPU/larger samples ran without those tests. Existing
host activity and thermal variation were not controlled.

Raw measurements: `results/native-20261201/collection/protocol.json`,
`samples.json`, `summary.json`. Short laptop timing windows vary with thermal and
other host workloads. Compare repeated medians, including matched arena/device
configurations; do not substitute another project's advertised throughput.
