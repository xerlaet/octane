# Playable-policy development

This single-lineage development track is separate from the controlled three-seed
reward study. It uses team-relative observations, larger networks, staged starts
and mixed opponents. Development results are exploratory and must not be pooled
with the original study as independent training seeds.

The selected rehearsal candidate and preserved baselines are listed in
[PROJECT_STATE.md](PROJECT_STATE.md). The initial playable policy remains at
`results/playable-20261201/selection.json`, with checkpoint
`runs/playable-20261201/checkpoints/17067960` and actor SHA256
`7ce12acbb1e85d2771cdb3aff8b60e31a98f58618d40177d9a95a5ddfad17a8f`.

## Implementation

| Module | Responsibility |
|---|---|
| `development.py` | Networks, PPO/GAE, imitation, evaluation and original training runner |
| `development_env.py` | Python simulator wrapper, rewards and curriculum |
| `native_env.py`, `native/collector.cpp` | Optional batched C++ collection |
| `practice.py`, `practice_runtime.py` | Initialization, recovery, rollout buffers and bounded continuation |
| `observations.py` | Authoritative 103-input encoder and 90-action contract |
| `policy.py`, `rlbot_adapter.py` | Checkpoint loading and live packet conversion |
| `league.py` | Frozen anchors and rolling development snapshots |
| `rehearsal_data.py` | Fixed source-policy observations and action probabilities |

The Python backend remains available. Native collection moves observation,
reward and teacher work into C++ and avoids per-step Python state conversion and
IPC; RocketSim physics was already native. Reset distributions remain in Python.
See [NATIVE_COLLECTION.md](NATIVE_COLLECTION.md) for builds, parity boundaries and
measured throughput. Collection-only speedups do not describe the entire PPO loop.

The original runner below starts with imitation. The practice runner skips that
phase when initializing a trained checkpoint and supports recovery with optimizers,
league and RNG state. Optional source-policy rehearsal is described in
[REHEARSAL_STUDY.md](REHEARSAL_STUDY.md). Default training settings are unchanged
when rehearsal is disabled.

## Run and time budget

From the repository root:

```bash
uv sync --locked
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run octane-develop \
  --output runs/playable-<new-name> --results results/playable-<new-name> \
  --minutes 54 --seed 2026
```

Both output paths must be new. The timer starts before benchmarking and data
collection. Training stops at 82% of the requested wall-clock budget, reserving
18% for checkpoint selection and final evaluation. A worker operation, optimizer
step or evaluation match already in progress may finish after its deadline.
Use a budget below 60 minutes when the entire workflow must fit roughly an hour.
`octane-develop` always starts fresh. For actor/critic initialization or full
optimizer recovery, use `octane-practice` as described in [PRACTICE.md](PRACTICE.md).
Simulator episodes restart on recovery; continuation is not bit-identical.

The initial run is `runs/playable-20261201/`; reviewable artifacts are exported
at completion to `results/playable-20261201/`. Full weights, optimizer states and
source snapshots remain under ignored `runs/`.

## Completed initial run

Seed 2026 completed in **44.9 minutes**, with 20,396,016 joint agent transitions
and 5,782 PPO optimizer steps. Validation selected checkpoint 17,067,960. Its
independent final outcomes were:

| Opponent | Wins | Losses | Draws | Mean goal differential |
|---|---:|---:|---:|---:|
| Scripted chaser | 6 | 3 | 3 | +1.0833 |
| Original shaped seed101 | 4 | 3 | 5 | -0.0833 |

It registered contact in all 24 matches (~15.43 contact intervals/minute), with a
median first contact at 2.667 seconds. The final results are less optimistic than
the selected checkpoint's eight-match validation (7W/0L/1D). Basic contact and
scoring are demonstrated; a clear strength advantage over the old policy and
strong actual-game play are not established. This is one seed and two limited
opponents, with no independent ablations of the many changed components.

Read `results/playable-20261201/summary.json`, `matches.csv`, `selection.json`,
`validation_summary.csv` and `training_progress.png`/`.svg`. Replay examples are
`replays/match-000.html` (chaser) and `replays/match-012.html` (old neural policy).
The final schedule has now been used. Use a new predeclared schedule (the runner's
--seed changes training and evaluation roots) for any subsequent fresh assessment.
The selected policy passed RLBot preflight; live checks demonstrated ball contact
and scoring. No quantitative actual-game win rate was measured.

## Model and input contract

- Separate actor and critic, each with ReLU hidden layers `[512, 512, 256]`.
- Actor: 90 categorical action choices, using the original discrete lookup table.
- `relative_v1`: 103 float32 inputs, implemented in `observations.py`.
- Layout: own-car features 21; ball 13; opponent 15; goals 12; pad timers 34;
  previous controller action 8. Relative vectors are projected onto car axes;
  world features and pad ordering use a consistent team orientation.
- Inputs use only information available in RLBot. Simulator-only contacts and
  curriculum labels are excluded. The last chosen action is reset at episode
  boundaries and RLBot inactive phases.
- Metadata records observation version, input dimension, hidden sizes and action
  table SHA-256. `SavedPolicy` rejects unknown versions or mismatched action tables.
  Historical 92-input policies still load using their original observation builder.

## Training and opponents

The runner benchmarks four/eight/twelve CPU RocketSim workers with CPU and GPU
batched inference, using the new environment. It chooses the highest measured
collection throughput. Short samples are noisy, so these numbers are hardware
configuration measurements rather than universal performance comparisons.

A frozen ball-chaser teacher labels up to 100,000 transitions. Collection includes
8% random actions to broaden recovery examples. Supervised cross-entropy with
0.08 label smoothing initializes the neural actor, with up to 3,000 updates.
Held-out label accuracy uses the last 15% of that sequence and is not independent
match validation. Adam momentum is reset before PPO; the critic starts fresh.

PPO uses:

- Fresh on-policy rollouts, nominally 32,768 joint agent transitions.
- Three epochs; 8,192-sample optimizer batches with 2,048-sample gradient
  accumulation chunks. Short remaining batches are used when at least 256 samples.
- Standardized advantages; clipped policy ratio 0.2; Huber critic loss.
- Gamma 0.995, GAE lambda 0.95, gradient norm cap 0.5.
- Learning rate decays linearly from 0.0002 to 0.00005.
- Entropy coefficient decays from 0.005 to 0.001.
- Early auxiliary teacher cross-entropy coefficient 0.05 decays to zero halfway
  through the scheduled collection/training period. The deployed controller
  always uses neural inference, with no scripted action fallback.
- An approximate KL check after each optimizer step stops additional PPO updates
  on that rollout when a probe exceeds 0.04. Reported KL is measured after updates.
- CPU workers exchange compact numeric arrays. Critic evaluation happens in
  large batches after collection, avoiding two tiny GPU calls every environment step.

Every episode chooses current-policy self-play, the frozen scripted chaser, or a
frozen policy snapshot refreshed every five minutes. Stage zero proportions are
15/75/10%; later proportions are 40/40/20%. In self-play both cars contribute
training transitions. Against a fixed opponent, only the learner's transitions
enter PPO. GAE remains separated by car and environment; terminal goals suppress
bootstrap, while timeouts retain bootstrap and cut recursion across the reset.

Training episodes end at goals, 30 seconds without a touch, or 60 seconds overall.
The eight-tick action repeat and simulator input delay are unchanged.

## Curriculum and rewards

Stage changes are applied when an episode resets. Stage one requires a mean of
at least eight learner contact intervals/minute over three rollouts. Stage two
requires at least 0.5 goals/minute and eight contacts/minute over five rollouts,
with at least one million joint agent transitions. These are training-state
metrics; curriculum starts can make them easier than regulation matches.

Starts retain 30% kickoffs. Early remaining starts emphasize nearby, reachable
ground balls and randomized ground play. Later starts add more general ground
play and occasional low airborne recovery states. Cars always retain legal field
positions and normal soccar physics.

| Component | Stage zero | Later stages |
|---|---:|---:|
| Score/concede | +10 / -10 | +10 / -10 |
| Contact interval | 1 | 0.25 |
| Normalized positive approach speed, per second | 0.75 | 0.25 |
| Positive facing alignment, per second | 0.1 | 0.02 |
| Signed velocity change toward opponent goal, on contact | 0.5 | 2 |
| Ball-position potential difference | 1 | 3 |
| Positive change in sqrt(boost/100) | 0.2 | 0.2 |
| Height-scaled aerial contact | 0 | Up to 0.5, stage two only |

Continuous approach/facing terms multiply the 8/120-second action duration.
Potential uses `gamma * Phi(next) - Phi(previous)`, where Phi is the bounded
ball-distance advantage between the goals and terminal Phi is zero. Contact
impulse is capped to [-1,1] before weighting. Boost only rewards pickup changes,
not standing still with a full tank. Each weighted contribution is logged per
learner simulated minute; those totals diagnose incentives, not playing strength.

## Validation, selection and deployment

Schedules are written before training. Seed 2026 uses new namespaces 202612010
(validation) and 202612011 (final), separate from the historical study. Each
opponent has paired blue/orange kickoff seeds.

Validation: four 120-second matches per opponent, against `ball_chaser_v1` and
the original frozen shaped seed-101 policy. Evaluate the imitation initialization,
then approximately every six minutes and at the end. Select by combined win rate,
then goal differential, then contact intervals/minute, retaining the earlier
checkpoint on exact ties. This small development validation set is noisy.

The selected checkpoint and SHA-256 are frozen in `selection.json` before the
final 12 x 180-second matches per opponent (24 total). Final outcomes do not
reselect the model. Native game rules/opponents differ from these simulator
matches, and only one training seed is used. A time-limited final evaluation is
explicitly reported as incomplete rather than a full successful evaluation.

Check the exported selection without launching the game:

```bash
uv run --project deployment/rlbot --locked python deployment/rlbot/run.py \
  --selection results/playable-20261201/selection.json --check
```

Omit `--check` to watch the selected model through Heroic/RLBot, or add `--play`
to play against it. `--checkpoint /absolute/checkpoint/path` also works. The
original frozen study model remains the launcher default unless explicitly chosen
otherwise. A fresh clone needs the ignored weights and run metadata as well.

Artifacts include full config/source provenance, benchmark measurements,
imitation diagnostics, training metrics, per-checkpoint validation matches,
selection hash, final per-match results, and standalone replay examples.

## Verification

```bash
uv run pytest -q
uv run ruff check src tests deployment/rlbot
uv run ruff format --check src tests deployment/rlbot
uv run --project deployment/rlbot --locked python -m pytest -q deployment/rlbot/test_runtime.py
```

Tests cover separate-trajectory GAE, terminal/timeout bootstrap, real optimizer
updates and post-update KL, encoder team symmetry and history, RLBot observation
parity, actual v5 packet inference for both observation versions, action identity
validation, reward direction, and real simulated contacts.

The prior two-minute pipeline check used seed 9091 and an intentionally short
rollout. It is not the main run; its final schedule was cut short by its deadline.
The failed first smoke used seed 9090 and stopped before imitation, after exposing
a short-budget timing bug. Neither smoke is part of the historical reward study.
