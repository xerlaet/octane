# Source-policy rehearsal comparison — December 2, 2026

**Completed around 20:19 Central in 3h12m; service inactive.** Both arms reached
251, 658, 240 joint transitions. Rehearsal selected its50, 331, 648-transition update;
ordinary PPO selected the unchanged source. Recommended live-check candidate:
`results/rehearsal-20261202/recommended_selection.json`, SHA256
`b6426bb32b4b79abbf73eacfbc7ab2dfcdceb2b265de16d1dadad11ef27eb94b`.
Final 59W/7L/6D versus source 58W/9L/5D, with retained classic 32/32 airborne goals,
ground 48/48 goals and varied 32/32 airborne contacts. Match gains are modest,
single-seed evidence; actual-game candidate strength/jumping remains unverified.
Selected-policy RLBot preflight passed. All final schedules are consumed; do not
relaunch/resume this experiment. See [PROJECT_STATE.md](PROJECT_STATE.md) for full final details.

The experiment had a fixed **9:30 p.m. Central cutoff** to reserve time for
live evaluation and artifact collection. Canonical plan: `configs/rehearsal-20261202.json`.
Launcher: `scripts/start_rehearsal_experiment.sh`. Check state before launching;
this plan is single-use and final schedules must never be reused as untouched.

The preceding matched curriculum study completed with neither trained arm meeting
classic airborne-retention gates. The latest control beat its initialization in
11/12 validation matches while losing most classic jumping behavior. This is
consumed development evidence, not independent final evidence for that actor.
It motivates directly regularizing behavior rather than only changing drill share.

## Question and protocol

Does source-policy rehearsal preserve jumping while PPO improves match strength?
Both arms initialize actor+critic from the preserved overnight selection SHA256
`70200f5296a351883de3cf2de3c3d2310c6f46926f00756c5f7d5e2d24462c65`, with fresh
optimizers. Control uses ordinary PPO; treatment adds 0.1 times
`KL(source probabilities || current probabilities)` on a fixed reference dataset.
The coefficient is predeclared, not chosen from final outcomes. It is experimental
and may constrain useful learning as well as protect skills.

Reference data: `runs/rehearsal-data-20261202/reference.npz` plus its JSON
provenance; 12, 288 observations, 4, 096 each from shooting, classic jump and varied
jump training trajectories. Seed 126001 and profile offsets are separate from
validation/final schedules. The preserved network controls both cars and labels
states with its full 90-action probability distribution. Jump profiles retain only
the attacking car's observations. No scripted teacher targets, forced jumps,
validation outcomes, or historical evaluation network supply rehearsal labels.
Observations include real previous controls from the native collection path.
Data are shuffled once, then sampled by deterministic cycling during optimization.
Each actor microbatch uses 256 rehearsal samples. Labels are fixed, gradients flow
only into the current actor, and PPO/GAE remains on newly collected on-policy data.

Both arms use the same reference file (coefficient 0 in control), seed 126101,
six/64 drill arenas, 512→512→256 networks, 103-input relative_v1, 90 actions,
eight-tick repeat/input delay, development_v1 rewards, league anchors/opportunities,
and 251, 658, 240 new joint transitions each (7, 680 full rollouts). Five equal
validation intervals, source fallback and existing classic/varied/ground gates
are unchanged. All schedules are prewritten under fresh namespaces
2026123000..3009. Each validation uses 12 × 180 s matches/opponent; final 24 × 300 s.
The chaser, original shaped101 and initialization bot are opponents; the last is
also a league anchor and is not an unseen-opponent generalization test.

Per-arm workflow cap 110 minutes/up to 100 active; global cap 250 minutes, additionally
bounded by the absolute 2026-12-03T03:30:00Z cutoff (December 2, 21:30 Central).
The service watchdog uses that absolute cutoff too. Failure to reach either
matched exposure target invalidates the matched-budget claim. Recovery/retention
and safe checkpoint behavior use the existing practice runner. Recovery requires
the same checksummed reference NPZ and original settings; episodes restart.
Do not resume a final-accessed namespace.

Freeze both arm selections and the preferred practical choice using validation
before final assessment. Final results do not reselect. Evaluate source and both
frozen selections on the same new complete matches and classic/varied/ground
suites. The current deployment pointer and all prior selections remain preserved.
If no eligible update wins, retain the jumping bot. This is one paired seed,
conditional on a previously selected source, with no across-training-seed
uncertainty or general performance guarantee. Rehearsal adds optimization work;
matched joint exposure is not matched compute time or learner sample count.

## Monitoring and deliverables

```bash
systemctl --user status octane-rehearsal-20261202.service
tail -f runs/rehearsal-20261202.log
tail -f runs/rehearsal-20261202/control.log
tail -f runs/rehearsal-20261202/rehearsal.log
```

Runs and small exports: `runs/rehearsal-20261202/`, `results/rehearsal-20261202/`.
Inspect completion status, exposure counts, hashes, final access and full final
identities. Exports include raw matches/skills, CSVs, comparison and validation
curves. Plot labels distinguish ordinary PPO from PPO+rehearsal. Training metrics
add the coefficient and fixed-reference KL diagnostic. KL is a behavior diagnostic,
not playing strength. Live videos can use the preserved jumping selection even if
the experiment fails or no update qualifies.

Implementation: `rehearsal_data.py`, optional default-off auxiliary loss in
`development.py`, checksummed loading in `practice.py`, forwarding in
`practice_runtime.py`, and generalized matched coordinator/report modules.
No installed upstream code or dependencies changed. Tests verify reference-KL
reduction with zero PPO advantage, data/hash rejection, and that paired launch
commands differ only in the treatment coefficient and output paths. Root 99 passed,
one sandbox CUDA skip, plus the added treatment-command parametrization passed.
Lint/format and shell syntax passed. End-to-end native CPU/PPO smoke and report
export are in `results/rehearsal-smoke-20261202/`; one-second smoke matches only
check pipeline functionality, not strength.
