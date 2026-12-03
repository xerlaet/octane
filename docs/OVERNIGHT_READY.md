# Overnight varied-curriculum experiment

Completed December 2, 2026. The original filename is retained for existing links.
The plan is consumed; do not rerun `scripts/start_overnight.sh` with this plan.

## Protocol

Canonical plan: `configs/overnight-ready-20261201.json`. Earlier ground/aerial
plans are superseded and retained for provenance. Output directories are
`runs/overnight-20261201/` and `results/overnight-20261201/`.

The experiment initialized actor and critic from
`results/aerial-ppo-20261201/selection.json`, checkpoint
`runs/aerial-ppo-20261201/training/checkpoints/24516224-latest-14`, SHA256
`8877870cb062fa03340d6b807fb4c6345abb52431c6128f033cb0bade30c776f`.
Optimizers started fresh. This was a new experiment, not an optimizer resume.
The source learned prepared jump shots but failed its strict ground-retention
promotion gate; natural jumping was not established at initialization.

Budget: 480 wall minutes, up to 450 active training minutes, with 15 minutes
reserved for final assessment and an 8h02m service watchdog. Seed 96101;
match namespaces 2026120700–703, classic/ground suites 704–707, varied validation
708 and varied final 709. All are now consumed.

Collection used 64 native arenas, eight physics threads, 32,768-transition
rollouts and CUDA. The 103-input/90-action contract, eight-tick repeat, simulator
delay, 512→512→256 networks and `development_v1` reward were unchanged.

Six arenas used `jump_shot_varied_v1`; each drill reset selected 50% aligned classic
and 50% varied jump starts. The remaining 58 arenas retained shooting starts.
Varied starts cover attacking, midfield and defensive positions, low boost,
legal randomized boost-pad timers and nearby/far moving opponents. Ball height
is 250–290 units; tasks last up to four seconds. No jump action is forced.
Reset proportions are not transition proportions.

Feasibility diagnostics reached airborne contact in 64/64 scripted varied starts,
with 20 goals. The initialization chose jump initially in 2/64 starts and reached
0/16 varied contacts in an independent functional probe. These were engineering
diagnostics, not evidence of trained generalization. Records are in
`results/overnight-prep-20261201/varied_start_feasibility.json`.

Normal arenas used 40% current self-play, 15% script and 45% frozen league.
Anchors included the stronger ground source, original scoring/practice policies
and aerial initialization, plus the latest three rolling snapshots. Historical
shaped101 remained evaluation-only.

Eligible checkpoints required classic airborne contact ≥50%, classic airborne
goals ≥25%, varied contact ≥25%, and ground goals at least initialization minus
one. Ranking used match win rate, varied contacts, goal difference and contact
rate, with earlier ties retained. Initialization remained a fallback; selection
froze before final assessment. Probes preserved training RNG.

## Completed result

Started at 00:16 Central and completed in 7h49m: 1,435,681,664 joint transitions,
394,998 optimizer steps. Validation selected
`runs/overnight-20261201/checkpoints/285507584-validation-53`, SHA256
`70200f5296a351883de3cf2de3c3d2310c6f46926f00756c5f7d5e2d24462c65`.

Fresh final matches: selected 69W/2L/1D versus initialization 52W/9L/11D, over
72 matches each. Later training lost classic airborne behavior; the latest actor
was not selected. Qualitative live observations included goals and occasional
jumps. The experiment is one lineage with limited opponents, not a general
strength or reliable aerial-flight result.

## Execution and recovery

The archived launcher created `octane-overnight-20261201.service`, logged to
`runs/overnight-20261201.log` and temporarily inhibited sleep. It changed no
persistent power setting. A service start alone does not establish training;
progress, optimizer counts and atomic checkpoint pointers are recorded separately.

Recovery saved models, optimizers, league, RNG and counters every 120 seconds,
retaining six recent recoveries and every 30th, plus protected baseline/validation/
final checkpoints. Episodes restart on resume. The wrapper subtracts elapsed wall
time since initial launch and preserves original directories. Since final access
is complete, this experiment cannot resume as a fresh assessment.

Preserved ground fallback: `results/stability-soak-20261201/training/selection.json`,
SHA256 `d94b81c518e7b26dc2affdf0875bc5649d22ccddf33ee5009c878a0ed5aee491`.
Original scoring selection: `results/shooting-20261201/control/selection.json`.

Earlier readiness checks are recorded in
`results/overnight-prep-20261201/readiness_verification.json`. Subsequent matched
allocation and rehearsal experiments are documented in
[CURRICULUM_STUDY.md](CURRICULUM_STUDY.md) and
[REHEARSAL_STUDY.md](REHEARSAL_STUDY.md).
