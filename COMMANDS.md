# Octane

A CS 6375 study of task-directed reward shaping for PPO in Rocket League 1v1.
Runs on Ubuntu with RocketSim; Rocket League itself is optional until deployment.

The controlled reward study and later playable-policy experiments are complete.
See [project status](docs/PROJECT_STATE.md) for selected checkpoints, results and
limitations. Final schedules have been consumed; follow-up work needs new output
paths and evaluation schedules.

## Play the selected bot

```bash
uv sync --project deployment/rlbot --locked
uv run --project deployment/rlbot --locked python deployment/rlbot/run.py \
  --selection results/rehearsal-20261202/recommended_selection.json --play
```

Omit `--play` to watch against built-in All-Star. Add `--check` to validate without
launching Rocket League. Deployment requires the local selected weights and
[RLBot setup](deployment/rlbot/README.md). The selected rehearsal policy retains
prepared jump-shot behavior; quantitative live-game strength remains unmeasured.

## Repository layout

| Directory | Contents |
|---|---|
| `src/octane/` | Environments, training, evaluation and experiment runners |
| `native/` | Optional C++ collection backend |
| `deployment/rlbot/` | Offline Rocket League integration |
| `configs/` | Reward settings and frozen experiment plans |
| `tests/` | Simulator, training, recovery and deployment-contract checks |
| `docs/` | Protocols, build instructions and result summaries |
| `results/` | Raw evaluations, frozen selections, CSVs, plots and replay examples |
| `runs/` | Ignored local checkpoints, logs and source snapshots |
| `reports/` | Course report and presentation sources |


## Quick checks

```bash
cd ~/projects/octane
uv sync --locked
uv run octane-smoke --steps 1000
uv run pytest -q
uv run octane-train --config configs/smoke.toml
```

Python 3.11 and dependency versions are locked in `uv.lock`, including the PPO
Git revision. Upstream libraries are installed dependencies, not nested clones.
CUDA is selected automatically when available; `--device cpu` forces CPU.
Training works in both a terminal and redirected/background jobs. In a terminal,
`p` pauses, `c` checkpoints, and `q` checkpoints and stops. Ctrl-C also saves the
current model. Stopping before the budget produces an incomplete status.

The smoke configuration validates the pipeline, not playing ability.

## Evaluate a checkpoint

Use the exact checkpoint folder reported by training (replace the example path):

```bash
uv run octane-evaluate \
  --checkpoint runs/smoke-<timestamp>/checkpoints/4096 \
  --matches 10 --seconds 300 --split validation
```

Or test the match runner with two scripted ball chasers:

```bash
uv run octane-evaluate --scripted --matches 2 --seconds 300
```

Every evaluation writes a fresh `runs/eval-<timestamp>/` directory containing:

- `matches.csv`: per-match seed, policy team, scores, result, simulated duration.
- `summary.json`: wins/losses/draws, win rate, average goal differential.
- `schedule.json`: paired seed schedule, split, match rules, checkpoint path/hash.

Use `--output results/<new-directory>` to save a small evaluation directly in Git.
Existing output directories are refused. Partial CSV results survive interrupted
runs; a summary is written only when all requested matches finish.

### Match protocol

- One policy versus the fixed `ball_chaser_v1` scripted opponent.
- The script drives toward the ball, steers left/right, and boosts when aligned
  and far away. It does not jump or aerial. It uses the policy's discrete action table.
- Default regulation is 300 seconds of simulated active play. Goals reset the
  cars/ball to kickoff but do not reset the match clock or score. No no-touch reset.
- Default ties are draws. `--overtime-seconds 60` enables up to 60 seconds of sudden
  death starting from kickoff; a remaining tie is still a draw.
- Time is rounded upward to an eight-physics-tick action interval (1/15 second).
  The protocol omits goal celebrations, kickoff countdowns, and the real game's
  zero-second ball-in-air rule. It is a defined simulator match, not an exact
  reproduction of every Rocket League match rule.
- Adjacent matches use the same kickoff RNG seed with the policy assigned to blue
  and then orange. Prefer an even number of matches. Policy actions are deterministic.
- `--seed 42` selects the repeatable root schedule. Validation and test use separate
  SeedSequence namespaces. Keep the same root seed, split, match count, and rules
  when comparing checkpoints. Evaluation reseeds before every match.
- Use validation while tuning. Only use `--split test --matches 100` once methods,
  budget, and checkpoint selection rules are frozen. Never tune on final test results.

## Train a playable bot on the laptop

The new single-seed development track adds relative observations, a larger
`[512, 512, 256]` actor/critic, a scripted-teacher imitation warm start, explicit
PPO updates, staged rewards/starts, and mixed training opponents. It preserves
the original reward-comparison workflow below.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run octane-develop \
  --output runs/playable-<new-name> --results results/playable-<new-name> \
  --minutes 54 --seed 2026
```

The budget includes benchmarking, imitation, training and evaluation. Use new
output paths. See [the development protocol](docs/DEVELOPMENT.md) for exact
settings, observation contract, reward weights, selection rules and limitations.

An optional C++ collector supports the same development PPO path with
`--collector native --sim-threads 8`. It batches arenas on native threads and
avoids Python per-step state conversion and worker IPC. Build instructions,
correctness limits and repeatable throughput measurements are in
[Native collection](docs/NATIVE_COLLECTION.md). The Python backend remains the
default. For continuation with recovery, use the
[`octane-practice` workflow](docs/PRACTICE.md), which loads an existing actor and
critic, skips imitation, and uses fresh evaluation schedules.

The opt-in [shooting reward comparison](docs/SHOOTING.md) tests goal-mouth
contact quality against the existing reward, with common varied shooting starts,
matched transition budgets and held-back match/shooting assessments. Legacy
reward/start defaults are preserved.

To load the preserved initial development selection:

```bash
uv run --project deployment/rlbot --locked python deployment/rlbot/run.py \
  --selection results/playable-20261201/selection.json
```

Add `--check` for a no-launch preflight, or `--play` to play against it yourself.

The initial run completed in **44.9 minutes**. In 12 fresh matches per opponent,
it recorded **6W/3L/3D against the chaser** and **4W/3L/5D against the old shaped
policy**, with contact in all 24 matches. These demonstrate basic contact/scoring,
not a clear strength advantage over the old model. See
[results](results/playable-20261201/summary.json) and
[training progress](results/playable-20261201/training_progress.png).

## Train the reward comparison

```bash
uv run octane-train --config configs/simple.toml --seed 42
uv run octane-train --config configs/shaped.toml --seed 42
```

Both pilot configurations use four workers, a 256-by-256 network, and one million
agent timesteps. All settings match except reward weights. These are starting
pilot settings; choose the final budget after inspecting validation learning curves.
Both cars use the current learning policy (self-play); the scripted opponent is
reserved for evaluation. Do not interpret training reward as a comparable score
between reward conditions.

| Component | Definition | Simple weight | Shaped weight |
|---|---|---:|---:|
| goal | +1 for own-team goal, -1 for opponent goal | 10 | 10 |
| touch | RLGym TouchReward (ball contact indicator) | 0.1 | 0.1 |
| speed_toward_ball | Positive car velocity toward ball / max car speed, capped at 1 | 0 | 0.001 |
| ball_to_goal | Signed ball velocity toward opposing goal / max ball speed, clipped to [-1,1] | 0 | 0.002 |
| defensive_position | Proximity to a ground anchor halfway between ball and own goal, falling to 0 at 4,000 units | 0 | 0.0002 |

Rewards are applied per action, with an eight-tick repeat and RLBot-like one-tick
input delay. Shaping terms are hypotheses, not proven optimal rewards. Check for
camping or other reward exploitation on validation before freezing their weights.
The simple condition preserves the proposal's goal/touch baseline.

Each training run creates `runs/<config>-<timestamp>/` with:

- `metadata.json`: resolved config, seed, Git revision/dirty flag, lock hash, resume parent.
- `metrics.csv`: PPO losses, entropy, update magnitudes, collection throughput, elapsed time.
- `reward_components/worker-<pid>.csv`: periodic means of raw/weighted reward terms,
  reported both per team and across both agents in each worker. Per-team columns
  avoid cancellation of signed goal/ball-velocity terms. Full blocks are written every 128
  environment steps and at episode resets; a partial block can be lost on forced exit.
- `checkpoints/<agent-timesteps>/`: model, optimizers, and upstream bookkeeping.
- `summary.json`: completion status, cumulative steps and model updates, elapsed time.

The first iteration's reported value loss and early episode reward may be `nan`
by the upstream logger's convention. Invalid model parameters fail checkpoint loading.
An on-policy buffer retains one fresh training batch; earlier setup smoke runs
used a three-batch buffer, so do not mix them with final experiment results.

### Resume and budgets

```bash
uv run octane-train --config configs/simple.toml \
  --resume runs/simple-<timestamp>/checkpoints/1000000 \
  --timesteps 2000000
```

The target is the **total** cumulative timestep count, not extra steps. Resume
creates a new output directory and leaves the parent run intact. Only the total
budget, device, and checkpoint frequency may change; incompatible reward, seed,
network, or other training settings are rejected.

Kickoff randomization follows each worker's seeded action-space RNG. Scheduling
between parallel workers still prevents a promise of bit-for-bit reproducibility.

Models, optimizers, and training bookkeeping resume; simulator states, experience
buffers, and RNG states do not. A resumed job is not bit-for-bit equivalent to an
uninterrupted job. Prefer uninterrupted runs with the same protocol for final
comparisons. Counts include transitions from both cars and can overshoot slightly
at worker batch boundaries. Setup time is included in run elapsed time.

For a shorter pilot use `--timesteps 100000` on either reward config. Evaluate
saved checkpoints on validation periodically before deciding to extend the budget.
After pilots, run three independent training seeds for each condition and evaluate
all six policies against the same held-out schedule. This workflow, across-seed
summaries, and plots are implemented; see the completed study below for actual results.

## Files and assets

- `src/octane/environment.py`: shared observations, actions, 1v1 training/evaluation environments.
- `src/octane/rewards.py`: reward terms and component diagnostics.
- `src/octane/opponents.py`: frozen scripted opponent.
- `src/octane/evaluate.py`: full-match evaluation and CSV/JSON exports.
- `src/octane/train.py`: configurable PPO, CSV metrics, resume, failure propagation.
- `src/octane/policy.py`: shared checkpoint loader for evaluation and rollout.
- `configs/`: smoke and paired pilot configurations.
- `tests/`: simulator, scoring, clock, overtime, seed schedule, rewards, and resume validation.
- `reports/`: copy of the initial report; the original report folder is unchanged.
- `results/`: small tracked outputs. Large logs/checkpoints stay in ignored `runs/`.

The installed RLGym package includes standard soccar collision meshes. No running
Rocket League game is needed. For alternative local assets, set `OCTANE_MESH_DIR`
to an absolute path before launching a command; local mesh files are ignored.

`uv run octane-rollout <checkpoint> --steps 500` still verifies policy reload in
self-play. This does not measure wins or losses.

## Play in Rocket League

An RLBot v5 adapter now supports offline standard 1v1 using the existing study
checkpoints. Setup and launch commands are in
[deployment/rlbot/README.md](deployment/rlbot/README.md). It has a separate locked
environment, Heroic match configs for watching or playing, and a no-launch check:

```bash
uv run --project deployment/rlbot --locked python deployment/rlbot/run.py --check
```

Historical study policies and later development policies share the deployment
adapter. Use the explicit selected-policy command above for the current candidate;
the launcher's legacy default remains the original shaped study policy. Add
`--scripted` to test the evaluation chaser without model weights.

## Playback and automated experiments

Add `--record` to `octane-evaluate` to save a standalone top-down HTML replay and
raw JSON for each match under the evaluation's `replays/` folder. Open an HTML
file in a browser: play/pause, seek, change speed, and step with arrow keys. It
shows the ball, both cars, heading, boost, score, and policy team. No web server
or running game is required. This is a ground-plane debugging view; full 3D
RLViser playback is not implemented.

Run a paired pilot with untrained, 10%, 50%, and final checkpoints evaluated on
the same validation schedule (default eight five-minute matches per checkpoint):

```bash
uv run octane-experiment --output runs/paired-pilot \
  --timesteps 1000000 --seeds 42 --device cuda
```

The command snapshots both configs and the validation schedule before training.
It retains checkpoints needed for evaluation, runs jobs sequentially to avoid
GPU contention, and records full training/evaluation logs. Final checkpoints
also get browser replays. It writes `learning_curve.csv`, `aggregate.json`,
`validation_learning_curve.png`/`.svg`, and `training_diagnostics.png`. To
regenerate plots, run `uv run octane-plot runs/paired-pilot`.

Curves use the requested checkpoint budget on the x-axis; `actual_timesteps`
records small worker-batching overshoots. A single training seed gets no
uncertainty band. Multiple training seeds show mean ± one sample standard
deviation across seed-level metrics, not an independence assumption about
paired matches. These are exploratory validation plots, not final test results.

After pilots and budget selection, `--seeds 42 43 44` runs the six independent
jobs. The experiment command **only evaluates validation**. Final test access
requires a separate `octane-evaluate --split test` invocation after the method,
budget, and checkpoint selection rule are frozen. Successful partial jobs and
logs remain available if a later job fails; output directories cannot be reused.

All CLI experiment commands should be run from the repository root. Do not
launch concurrent training while the experiment command is locating new runs.
Checkpoint resume restarts simulator/RNG state as described above; use fresh
uninterrupted runs for the final independent seeds.

`octane-finalize <experiment-directory> --output <new-test-directory>` freezes
the validation-selected trained checkpoints before running 100 test matches per
seed. Selection maximizes validation win rate, then goal differential, with the
earliest trained checkpoint breaking ties. The untrained step-zero checkpoint is
diagnostic only. The finalizer requires both conditions and at least three seeds,
writes the model hashes and test schedule before evaluation, and exports seed-level
test results plus means and standard deviations across training seeds.

## References

- [RLGym quickstart](https://rlgym.org/Getting%20Started/quickstart/)
- [RLGym training guide](https://rlgym.org/Rocket%20League/training_an_agent/)
- [RLGym-PPO](https://github.com/AechPro/rlgym-ppo)
- [RocketSim](https://github.com/ZealanL/RocketSim)
- [RLBot v5 Linux support](https://wiki.rlbot.org/v5/framework/operating-system-support/)

Octane wraps these libraries with experiment code. Initial environment and PPO
parameter choices are adapted from the RLGym quickstart. Two narrowly scoped
compatibility hooks support CSV reporting and noninteractive input in the pinned
PPO version; library source files are not modified.

## Completed reward-shaping study

Six fresh runs (simple/shaped × seeds 101, 102, 103) used a fixed four-million-agent-timestep budget each. Pilot seed 42 was used only for setup and budget selection. Validation selected trained checkpoints before 100 test matches per seed.

See `results/reward-study/study_summary.json`, `test_results.csv`, `test_comparison.png`, and `validation_learning_curve.png`. Browser examples are `simple-replay.html` and `shaped-replay.html`; they show validation-selected policies from the best validation seed in each condition. Full logs, snapshots, and checkpoint weights remain in `runs/reward-study/` and the run paths in its manifest.

To repeat the fixed workflow with a fresh output directory:

```bash
uv run octane-experiment --output runs/repeat-study --timesteps 4000000 \
  --seeds 101 102 103 --fractions 0.025 0.125 0.5 1 --device cuda
uv run octane-finalize runs/repeat-study --output results/repeat-study
```

Additional protocols:

- [Practice and recovery](docs/PRACTICE.md)
- [League and long-run execution](docs/LONG_RUN.md)
- [Completed overnight curriculum](docs/OVERNIGHT_READY.md)
- [Matched drill allocation](docs/CURRICULUM_STUDY.md)
- [Source-policy rehearsal](docs/REHEARSAL_STUDY.md)
