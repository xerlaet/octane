# Octane maintenance instructions

## Before editing

Read `docs/PROJECT_STATE.md`, `README.md` and `pyproject.toml`. For playable-policy
or native work, also read `docs/DEVELOPMENT.md`. Check `git status --short` and any
more specific instructions. The repository has no initial commit; untracked files
are project content, not disposable scratch files.

Work in `/home/robert/projects/octane`. Leave the original proposal directory
`~/school/6375/project_report_initial` alone unless explicitly requested. Keep
`reports/` separate from code-only maintenance. After substantive changes, update
`docs/PROJECT_STATE.md` with changes, actual verification and outstanding work.
Keep it a concise technical status document.

## Environment

Use `uv` and Python 3.11. Preserve `uv.lock`, including the pinned upstream PPO
revision; do not update dependencies incidentally or clone libraries into this
repository. Never fix project bugs by editing installed upstream source.

The development host has an RTX 4070 Laptop GPU with 8 GB VRAM. Sandboxing can
hide a working GPU: check execution permissions and host visibility before
concluding that a driver is broken. Follow the active sandbox rules.

## Current policies and completed experiments

- Recommended candidate: `results/rehearsal-20261202/recommended_selection.json`.
- Preserved jumping policy: `results/overnight-20261201/selection.json`.
- Ground fallback: `results/stability-soak-20261201/training/selection.json`.
- Original scoring policy: `results/shooting-20261201/control/selection.json`.
- Original playable policy: `results/playable-20261201/selection.json`.

Read actual checkpoint paths and hashes from selection manifests. Do not guess
run directory names, replace original weights, or select the latest checkpoint
merely because it is newer. All recorded final schedules are consumed. Completed
launch plans and old recovery scripts are historical, not instructions to train.
New experiments require a concrete budget, new output paths and fresh schedules.
Training stays on the laptop; development results use one training seed unless a
new protocol specifies otherwise. No training is currently scheduled.

## Checks

From the repository root:

```bash
uv sync --locked
uv run pytest -q
uv run ruff check src tests
uv run ruff format --check src tests
uv run octane-smoke --steps 1000
```

For policy-loading or deployment changes, also run:

```bash
uv run ruff check src tests deployment/rlbot
uv run ruff format --check src tests deployment/rlbot
uv run --project deployment/rlbot --locked python -m pytest -q deployment/rlbot/test_runtime.py
```

Use checks appropriate to the change. Documentation does not require training.
A pipeline check is `uv run octane-train --config configs/smoke.toml`; it does not
establish playing strength. Do not repeat expensive experiments to recover context.

## Experiment integrity

Preserve raw results, frozen selections, hashes, configs and historical commands.
Use new directories for follow-up work; never relabel old results. Do not delete
files merely because they are untracked or belong to an earlier study.

Compare win rate and goal differential, not reward totals across definitions.
Match observations, actions, architecture, opponents and budgets when reward
shaping is the intended variable. Historical training is self-play, with chaser
evaluation. Development uses script/current self-play/frozen development policies;
old shaped seed101 remains evaluation-only.

Training episodes end at goals or timeouts. Evaluation preserves clock and score
across goals and disables no-touch resets. Record the exact match rules.
Uncertainty is across independent training seeds; plotted sample SD is neither a
confidence interval nor a significance test. Development lineages and prepared
skill probes do not establish broad strength or actual-game win rates.

## Contracts and recovery

- Preserve the 90-action hash, eight physics ticks per action and simulator delay.
- `observations.py` defines the 103-input `relative_v1` contract. Historical
  92-input checkpoints retain their original encoder.
- `diagnostics.py` seeds kickoff randomization through each worker's action space.
- `train.py` uses a one-batch buffer, scoped upstream hooks and private `_learn()`
  to propagate errors. Recheck these bridges before any PPO upgrade.
- `octane-develop` starts fresh with imitation. `octane-practice --initialize`
  restores actor/critic with fresh optimizers; `--resume` restores optimizer,
  league, counters and RNG state. Episodes restart; continuation is not bit-identical.
- A completed final-accessed experiment requires new initialization and evaluation
  namespaces. Do not resume it while claiming a fresh final test.
- Keep the Python collector and working deployment path. Separate native parity/
  speed checks from reward or architecture experiments. Quote measured laptop
  throughput and distinguish collection-only from full-loop timing.
- `runs/`, environments, local meshes, binaries and caches stay ignored. Keep
  large model weights/logs out of Git; `results/` holds reviewable evidence.
