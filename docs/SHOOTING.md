# Goal-directed contact comparison

Live checks of the practice candidate showed more frequent contact and improved
movement, but weak goal-directed hitting.
This experiment compares two reward profiles from that same checkpoint. It keeps
`relative_v1`, all 90 actions, the [512,512,256] actor/critic, action repeat/delay,
PPO configuration and opponent mixture fixed.

## Reward profiles

`development_v1` is the previous development reward, unchanged. Its fourth shaping
component remains labeled `impulse` in logs. `goal_directed_v1` replaces that slot
with `contact_quality`, reduces generic contact reward from .25 to .1 and approach
weight from .25/second to .1/second (stage-two values). The other six component
weights remain unchanged, including score/concede +10/-10. Explicit profiles and
component names are recorded in metadata/recovery settings; old artifacts are not
reinterpreted. The new profile uses .1 contact/.1 approach and quality weight 2 at
all stages; this comparison starts at stage two.

For a goal at y = +/-5120, a cheap trajectory proxy checks the forward velocity,
time to its plane (up to six seconds), x at that plane and approximate z. Horizontal
motion is a straight ray. Vertical motion includes gravity 650 and up to eight
floor bounces with restitution .6, settling below rebound speed 60. It ignores
cars, walls, ceilings, spin and drag: **not a scoring probability or full physics
prediction**. Actual match results and shooting conversion are assessed separately.

The goal opening uses ball-center margins: half-width 892.755 minus radius 91.25,
height 642.775 minus radius. Quality equals capped forward speed/2300, multiplied
by horizontal/vertical alignment and 1/(1+time/3). Alignment is full inside these
margins and fades linearly over 350 units sideways / 200 units above the opening.
The diagnostic on-target flag uses the strict opening, without the fade bands.

Signed quality is opponent-goal quality minus own-goal quality. On a contact
interval the new reward is `2 * clip(after_signed - before_signed, -1, 1)`. Both
velocities are evaluated at the **same post-step position**, so merely advancing
an unchanged ball does not generate quality credit. Reducing own-goal threat earns
credit; making a lateral/backward touch without creating a direct threat does not
automatically incur a penalty. No contact means no quality reward. Inputs stay
unchanged; none of these simulator reward/diagnostic labels enter observations.

Credit uses the net ball velocity change across the eight-tick interval, as the
old impulse reward did. It cannot uniquely attribute simultaneous opposing touches
or separate all wall/physics effects from the player's impact. This approximation
and the six-second horizon are deliberate limits of the first candidate.

## Common shooting curriculum

Both arms use `shooting_v1`: 40% dedicated ground shots and 60% the existing
curriculum (including approximately 18% actual kickoffs overall). Dedicated shots
vary ball x/y, target location within the opening, approach distance, sideways
offset, car speed and boost. One third are easy aligned shots, one third require
an angled approach, and one third add a nearby defender. Normal play, recoveries
and kickoffs remain. The effect of changing curriculum itself is **not isolated**;
this is a reward-profile comparison within the same new start distribution.

## Declared comparison

Run with:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m octane.shooting_experiment \
  --output runs/shooting-NEW --results results/shooting-NEW \
  --seed NEW-SEED --namespace NEW-NAMESPACE
```

The December 1 experiment uses `runs/shooting-20261201/` and
`results/shooting-20261201/`; `plan.json` is written before either arm runs.
Initialization is the SHA-verified selected practice checkpoint
`62390272-latest-24`. Seed 94101, validation namespace 2026120150, final namespace
2026120151, shooting namespace 2026120153. Control runs first, candidate second;
no thermal/order-control claim is made.

Each arm collects **16,023,552 joint transitions**, using 64 arenas/eight native
threads/CUDA, rollout 32,768, identical optimizer settings, source actor/critic and
fresh optimizers. LR and entropy interpolate by transition count for this matched
exposure test. Validation/frozen-snapshot refresh occur at matched transition
thresholds around the midpoint; final validation occurs at the target. Learner
counts can differ because opponent modes apply per episode and trajectories change.
The safety caps are eight active training minutes / fifteen workflow minutes per
arm and thirty-five minutes for the complete comparison. Failure to reach either
arm's exposure target aborts the matched comparison instead of reporting equivalence.

Validation: eight paired 120-second matches per opponent (16 per checkpoint),
against the chaser and old shaped seed101. Initialization remains eligible;
complete validation win rate, then goal difference, then contacts/minute selects
within each arm. Final is deferred until **both arm selections are frozen**.

Final: source + selected control + selected candidate each play the same 16 paired
180-second matches per opponent (32 matches/policy). They also complete the same
48 team-paired, seeded, eight-second shooting trials across easy/angled/guarded
starts. The guarded trials use the scripted chaser as defender; other trials use
a stationary distant opponent. Real goals determine conversion; contact-direction
metrics are trajectory proxies. Final does not reselect checkpoints or automatically
replace the existing deployment selection. All final schedules become consumed.

Training logs add on-target, own-target and wide-touch fractions, mean signed
quality gain and on-target forward speed. Full-match logs include the same contact
proxy counts. The short `shooting-smoke-20261201` comparison used two-second matches
and small budgets: pipeline evidence only. Tests cover geometry (ground/wide/high/
away), saves/own goals/no free progress, team symmetry, randomized Python/C++
quality parity, all three-stage reward parity and paired shooting-start generation.
The old native transition/reward/observation tests still pass.

## Completed December 1 result

The comparison finished in 11.62 workflow minutes. Each arm used exactly
16,023,552 joint transitions; active training was 4.16 minutes for control and
4.42 for candidate. Both selections froze before the final assessments.

| Assessment | Starting policy | Current rewards + shooting starts | New rewards + shooting starts |
|---|---:|---:|---:|
| Real shooting goals / 48 trials | 25 | 46 | 44 |
| Match W/L/D / 32 matches | 25/5/2 | 28/0/4 | 24/4/4 |
| Goal difference / match | +2.375 | +4.000 | +2.594 |

The current-reward control is the better candidate for a qualitative live check
in this exploratory comparison. Keep the new reward optional. Both learned on the
same shooting curriculum, so gains over the starting policy cannot be attributed
solely to the curriculum versus additional training. These are single-lineage
results with limited opponents/trials; all schedules are now used.

Identical initialization weights yielded different chaser scores in four baseline
validation matches across processes. Long simulator trajectories are not perfectly
reproducible from kickoff seeds alone. Furthermore, the new reward increased its
training direction proxy without beating the control on real goals. Read actual
match and trial outcomes alongside the diagnostic proxy, not reward totals.

Raw artifacts: `results/shooting-20261201/plan.json`, `frozen_selections.json`,
`final-*.json`, `shooting-*.json`, per-policy CSVs and `verification.json`.
Plots: `comparison.png/.svg`, `learning.png/.svg`. Both policies passed no-launch
preflight; no actual-game confirmation or default deployment change was made.
Recommended manifest: `results/shooting-20261201/control/selection.json`.
