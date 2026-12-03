# Bounded practice and continuation

`octane-practice` continues the development network using the existing PPO,
observations, action table and reward definitions. `octane-develop` remains the
original fresh-start/imitation workflow for reproducibility.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run octane-practice \
  --initialize runs/playable-20261201/checkpoints/17067960 \
  --output runs/practice-NEW --results results/practice-NEW \
  --train-minutes 20 --minutes 40 --reserve-minutes 8 \
  --seed 73106 --namespace 2026120120
```

Use a new seed, namespace and output paths for each new experiment. This example
is the declared December 1 practice protocol; do not reuse its final schedule as
fresh after it completes. The pre-run plan is `results/practice-plan-20261201.json`.

Initialization loads and validates actor/critic weights, starts fresh optimizers,
retains the source curriculum stage, skips imitation and disables auxiliary
teacher loss. Learning rate and entropy start at the source checkpoint's recorded
values, decaying to 5e-5 and .001 over the active training target. This is a new
continuation experiment, not exact restoration of the old simulator/trainer.

The default native full-loop benchmark tests 32/64 arenas with 4/8 threads, two
repeats each, one warmup plus two timed complete PPO rollouts per repeat. It chooses
median learner transitions/s. It includes mixed-opponent inference, observations,
rewards, resets, rollout storage, critic evaluation, GAE and optimizer updates;
startup/validation/checkpointing are excluded. Benchmark models are discarded.
`--workers N --sim-threads T` selects a fixed configuration instead.

The direct batch boundary avoids splitting and concatenating native outputs.
Rollout arrays are preallocated; frozen opponents only infer the observations
they control. Imitation loss is not calculated at zero coefficient. Metrics report
joint and learner throughput, inference/environment/critic/PPO times, contact/goal
rates, KL, entropy and reward components. Counts include both cars before opponent
masking; learner counts are recorded separately. There is no opponent-pool change.

## Recovery

Checkpoints are written to temporary directories and published with an atomic
rename. A checksum manifest covers model, optimizer, frozen policy, progress and
RNG files; an atomically replaced `latest.json` points to the latest complete
checkpoint. The actor file retains the shared evaluation/RLBot format. A failed
write leaves the previous checkpoint/pointer valid. Recovery checkpoints default
to every 60 wall-clock seconds at completed update boundaries.

SIGINT/SIGTERM request a graceful stop at the next safe boundary and save current
weights. An unexpected exception preserves the latest complete checkpoint and
writes `failure.json`. Small logs/results are exported on failure or interruption.

```bash
uv run octane-practice --resume runs/practice-OLD/checkpoints/EXACT-PATH \
  --output runs/practice-RESUMED --results results/practice-RESUMED \
  --train-minutes 20 --minutes 40 --reserve-minutes 8 \
  --seed 73106 --namespace 2026120120
```

Use the original seed, collector, rollout and evaluation settings. `--train-minutes`
is the **total cumulative active training target**, not additional minutes. The
original decay horizon remains fixed on resume. Resume restores actor/critic,
optimizers, frozen snapshot, stage, recent curriculum metrics, counters, cumulative
active training time, training RNG state and native curriculum reset RNG streams.
Simulator episodes restart, in-flight rollouts are discarded and episode opponents
are sampled again. Internal RocketSim respawn RNG is not restored. This is not
bit-identical uninterrupted training. Original initialization baseline and prior
validation winner are retained and reassessed. Parent directories are preserved.

A completed experiment whose final schedule has been accessed must use
`--initialize` with a new schedule for further practice; `--resume` refuses to
reuse its final split. Source checkpoint and metadata must remain accessible.

## Evaluation and budget

Training time accumulates collection, critic and PPO cycles, excluding periodic
validation/checkpointing. The independent workflow cap covers benchmark, training
and evaluation. Training stops before the fixed final reserve even if its active
target is unmet. An operation or match already in progress can finish after a
limit. Completion status must be read alongside actual active training time.

The declared practice uses 12 paired 120-second validation matches per opponent,
against the chaser and historical shaped seed101. Initialization is evaluated on
the same schedule and participates in selection. Only complete evaluations with
the exact declared match identities can select; ties retain the earlier policy.
Evaluation restores training RNG afterward. The historical shaped network stays
an evaluation opponent.

Selection is frozen before running 12 paired 180-second final matches per opponent
for both selected and initialization policies. Both use identical final seeds;
final outcomes never reselect weights. Final regulation rules remain the historical
full-match evaluator's rules. Replays are saved for two selected-policy matches.
This is one development lineage with two limited opponents, not evidence of broad
strength or consistency across independent training seeds. Existing deployment
selection is never automatically replaced.

Tests include real native collect/PPO updates, exact optimizer/RNG restoration,
checkpoint corruption, failed atomic saves, incomplete/wrong-schedule selection,
evaluation RNG isolation and native batch/legacy parity. A separate process-level
SIGTERM/resume check is recorded under `runs/practice-interrupt-check-20261201/`
and `runs/practice-resume-check-20261201/`. Tiny smoke match scores are functionality
checks only. The full practice artifacts use a separate seed and schedules.

## Completed December 1 practice

Artifacts: `results/practice-native-20261201/`. The workflow completed in 22.57
minutes, including 20.00 active training minutes; 62.39 million new joint / 43.26
million learner transitions and 17,217 optimizer steps. Sustained median throughput
was 52,839 joint / 36,468 learner transitions/s. Five complete validations selected
checkpoint `62390272-latest-24`; selection froze before final evaluation.

On 24 fresh paired final matches per policy, initialization recorded 13W/5L/6D,
+0.667 goals/match; selected policy recorded 17W/3L/4D, +2.292. Most win-rate gains
were against the old shaped network. See `comparison.json`, `paired_matches.csv`,
`training_progress.png` and `final_comparison.png` for evidence and limitations.
Both validation and final schedules are now consumed. This candidate passed RLBot
preflight; actual-game play is unverified and the old deployment selection remains
unchanged. Use a new namespace and initialization for another experiment.

## Optional reward experiments

`--reward-profile development_v1|goal_directed_v1` and
`--start-profile development_v1|shooting_v1` explicitly select the new profiles;
legacy defaults remain unchanged. `--max-transitions`,
`--evaluate-every-transitions`, `--snapshot-every-transitions` support matched
exposure comparisons and transition-based LR/entropy decay. `--defer-final`
freezes validation selection without opening the final schedule; the shooting
coordinator waits for both arms before assessment. See [SHOOTING.md](SHOOTING.md).
