# Matched curriculum allocation study — December 2, 2026

Completed around 14:59 Central in 4h05m; service inactive. Both arms reached the
matched 335, 544, 320 joint-transition target. Neither trained arm retained the
required classic airborne behavior, so both selected the unchanged starting bot.
Preferred selection remains the overnight bot. See [PROJECT_STATE.md](PROJECT_STATE.md)
for the distinction between trained validation outcomes and final assessments of
the identical fallback weights. All final schedules are consumed; do not relaunch.

This experiment tests skill retention and match strength under matched training
exposure. The overnight selection is the preserved initialization and fallback.
Qualitative live observations included goals, occasional jumps and an unfinished
All-Star match reaching 3–3; no completed matchup win rate was measured.

Canonical predeclared plan: `configs/curriculum-20261202.json`. Experiment code:
`src/octane/curriculum_experiment.py`. This is a new initialization experiment,
not a resume of the overnight run's consumed final namespace.

Question: does increasing varied jump practice improve skill retention and match
strength at matched joint-transition exposure? The overnight selected checkpoint
retained 16/16 classic jump contacts and 20/24 ground validation goals; its final
checkpoint had 0/16 classic contacts and 8/24 ground goals on that same consumed
validation set. This motivates testing allocation, but does not establish its
cause. Those old results are development evidence, not new final observations.

## Protocol

- Control: six drill arenas out of 64 (`--drill-fraction 0.1`).
- Treatment: 16 drill arenas out of 64 (`--drill-fraction 0.25`).
- Each drill reset uses 50% classic aligned and 50% varied jump starts. Normal
  arenas retain shooting starts. Reset proportions are not transition shares.
- Both start from `results/overnight-20261201/selection.json`, SHA256
  `70200f5296a351883de3cf2de3c3d2310c6f46926f00756c5f7d5e2d24462c65`.
  Actor and critic load, with fresh optimizers in each arm.
- Each receives exactly 335, 544, 320 new joint transitions (10, 240 full rollouts).
  Same seed 116101, relative_v1/103 inputs, 90 actions, eight-tick repeat/input
  delay, networks, rewards, PPO settings and league anchors. Rolling snapshots
  refresh at equal transition opportunities. Opponent weights evolve separately.
- Five equally spaced validation opportunities, plus initialization and final
  validation; baseline remains eligible. Shared seed/namespace 2026122000..2009
  schedules are saved before training. Validation has 12 matches/opponent at
  180 seconds; final 24/opponent at 300 seconds. Opponents are chaser, old shaped101
  (evaluation only), and the initialization bot (also a training league anchor).
- Existing skill gates: classic contact ≥ 50%, classic airborne goals ≥ 25%,
  varied contact ≥ 25%, ground goals ≥ initialization minus one of 24. Eligible
  candidates rank by complete-match win rate, varied contacts, goal difference,
  contacts/minute; earlier tie. Both arm selections and the preferred practical
  candidate are frozen using validation before opening any final schedule.
- Assess source and both frozen selections on identical fresh final matches and
  classic/varied/ground suites. Save raw outcomes and per-opponent metrics.
  Final results never reselect a checkpoint or switch deployment automatically.

This is one paired seed, conditional on a previously selected source. It cannot
estimate across-training-seed uncertainty or prove broad generalization. Match
counts are not independent training replicates. Joint exposure is matched;
learner exposure and actual drill transition proportions can differ. Report
each opponent separately to avoid hiding effects behind old-network blowouts.
Built-in All-Star requires the actual game and is not a RocketSim opponent.

## Budget, execution and artifacts

Each arm has a 150-minute workflow cap, up to 140 active minutes, stopping at the
fixed transition target if earlier. Global cap 330 minutes (5h30); service hard
cutoff 332 minutes. If either arm misses its exposure target, the coordinator
fails rather than claiming a matched comparison. The final 30 minutes are reserved
by the total cap beyond the two arm caps. This leaves several hours before the
December 2 23:59 Central submission deadline. Keep the laptop plugged in.

```bash
bash scripts/start_curriculum_experiment.sh
systemctl --user status octane-curriculum-20261202.service
tail -f runs/curriculum-20261202.log
tail -f runs/curriculum-20261202/control.log
```

The service runs independently of the launching terminal and temporarily blocks sleep.
Outputs: `runs/curriculum-20261202/`, `results/curriculum-20261202/`. Recovery
every 120 seconds, retaining six recent/every 30th plus protected checkpoints.
The coordinator does not automatically resume failures: preserve its plan,
recovery, logs and schedules and inspect the stopping point before recovery.
Signal the practice child for a graceful training stop. After final access,
that arm cannot resume its consumed evaluation namespace.

At completion inspect `summary.json`, `frozen_selections.json`,
`recommendation.json`, `recommended_selection.json`, `match_outcomes.csv`,
`skill_summary.csv`, raw `final-*.json` and skill JSONs. The service also exports
`comparison.png/.pdf` and `validation_curves.png/.pdf`; these are descriptive
single-seed figures without fabricated uncertainty bands. Regenerate with:

```bash
MPLCONFIGDIR=/tmp/octane-curriculum-mpl .venv/bin/python -m octane.curriculum_report results/curriculum-20261202
```

Functionality check: `results/curriculum-smoke-20261202/`, two native CPU arms,
5, 120 transitions each, actual PPO, all three skill suites, frozen selections and
final identities, completed in 57.08 seconds. One-second smoke matches are pipeline
checks only. Smoke seed 116199 differs from the older varied smoke despite sharing
its namespace numbers; no fresh-strength claim uses smoke outcomes. Report export
is checked separately. Root 97 tests passed/one sandbox CUDA variant skipped;
lint/format and launcher shell syntax passed before real launch.
