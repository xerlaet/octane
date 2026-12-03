# Octane: Rocket League 1v1 Bot

Solo CS 6375 Machine Learning project. The main study compares simple and shaped
rewards for PPO across three paired training seeds. A separate development track
adds a stronger playable bot, native collection, and skill-retention experiments.

## Install

Use Python 3.11 and [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync --locked
uv run pytest -q
uv run octane-smoke --steps 1000
```

Dependencies and the upstream PPO revision are pinned in `uv.lock`. Training was
run on Ubuntu with an RTX 4070 Laptop GPU (8 GB). The commands below use CUDA;
replace `--device cuda` with `--device cpu` for CPU training.

## Data

No external dataset or Rocket League installation is needed for the study.
Training data are generated through RocketSim 1v1 self-play; the installed RLGym
package supplies the standard arena collision meshes. Evaluation also runs in
the simulator, against a fixed scripted ball chaser.

Saved final scores, evaluation schedules, checkpoint hashes, and plots are in
[`results/reward-study/`](results/reward-study/). Large weights and training logs
are local under ignored `runs/`; they are not included automatically in a source
ZIP or Git repository. Fresh training below generates new checkpoints.

## Reproduce the report tables and figure

Using the saved scores, without retraining:

```bash
uv run python reports/summarize_results.py
uv run python reports/generate_figures.py
```

- Table 1: means and sample standard deviations across the three training seeds.
- Table 2: seed-level wins, losses, draws, and goal difference.
- Figure 1: `reports/figures/paired_seeds.pdf` and `.png`.

Both scripts read `results/reward-study/test_results.csv`. The summary script
prints both tables. The figure script regenerates the report figure; the slide
copy can be refreshed with:

```bash
cp reports/figures/paired_seeds.png reports/presentation/public/paired_seeds.png
```

## Repeat training and evaluation

The controlled study uses **training seeds 101, 102, and 103**, with about
**4 million agent transitions per method per seed**. Pilot seed 42 was used only
for setup. Validation and final evaluation use root seed 42 in separate split
namespaces; validation selects checkpoints before final evaluation.

Run the same protocol in new output directories:

```bash
uv run octane-experiment --output runs/repeat-study \
  --timesteps 4000000 --seeds 101 102 103 \
  --fractions 0.025 0.125 0.5 1 --matches 8 --seconds 300 --device cuda
uv run octane-finalize runs/repeat-study \
  --output results/repeat-study --matches 100 --test-seed 42
```

The first command trains both reward conditions and writes validation curves.
The second freezes the selected checkpoints, runs 600 final matches, and writes
`test_results.csv`, `test_summary.json`, and `test_comparison.png`/`.svg` under
`results/repeat-study/`. To print tables from the new scores:

```bash
uv run python reports/summarize_results.py results/repeat-study/test_results.csv
```

The original workflow took about 56 minutes on the laptop; runtime and exact
weights can vary. Existing output directories are refused. These commands
replicate the recorded protocol; further tuning needs fresh final schedules.

## Report, slides, and playable bot

- Report: [`reports/final_report.pdf`](reports/final_report.pdf).
- Slidev talk: [`reports/presentation/README.md`](reports/presentation/README.md).
- Live-game setup: [`deployment/rlbot/README.md`](deployment/rlbot/README.md).
- Full command reference: [`COMMANDS.md`](COMMANDS.md).

The demo uses a later 103-input, 512–512–256 policy; the controlled comparison
uses 92 inputs and 256–256 networks. Development results are separate from the
three-seed reward study. Running the selected bot requires its saved weights
and a Rocket League/RLBot installation.
