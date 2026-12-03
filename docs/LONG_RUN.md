# League training and bounded execution

The recorded pilots, stability soak, aerial pilot, overnight curriculum and
retention comparisons are complete. Their final schedules are consumed. See
[PROJECT_STATE.md](PROJECT_STATE.md) for current selections and evidence paths.
Do not relaunch completed plans as new experiments.

## Opponent league

`--league` uses checksum-verified development anchors, the initialization policy
when distinct, and the latest three rolling snapshots. Normal arenas sample
40% current self-play, 15% scripted opposition and 45% uniformly sampled frozen
league opposition. An assigned opponent stays active until the episode ends,
even if its weights leave the sampling pool. Historical shaped seed101 is reserved
for evaluation and is never a training opponent.

`--strong-validation` adds the initialization policy as a regression opponent,
alongside the chaser and historical shaped101. Initialization may also be a
league anchor; this is not an unseen-opponent generalization test. Metadata
records all opponent paths and hashes.

## Jump curriculum

`low_intercept_v1` uses a 0.8-second contact task. `jump_shot_v1` uses aligned
low jump shots; `jump_shot_varied_v1` mixes classic and varied starts. The latter
varies location, boost, pad cooldowns, approach and opponent state. The configured
drill fraction assigns arenas; reset proportions do not equal transition shares.

Success requires actual contact with car height above 70 and ball height above
180 units. A drill deadline is a true terminal with zero bootstrap and terminal
potential, not a continuing-episode timeout. No airtime reward or forced jump
controls are added. These tasks test low jumping contacts, not full aerial flight.

`interceptions.py` measures contacts on team-paired starts; `shooting_suite.py`
measures simulator goals. Neither replaces complete-match or live-game assessment.
Training logs distinguish joint transitions, learner transitions and drill exposure.

## Budgets and recovery

Declare the source checkpoint, seed, new output paths, independent evaluation
namespaces, exposure target and wall-clock cap before training. For matched
comparisons, both arms must reach their exposure targets; a timeout is not proof
of equal training. Reserve time for frozen selection and final assessment.

The practice runner records active collection/critic/PPO time separately from
workflow time. Validation, checkpointing and setup count against the workflow cap.
Checks occur at safe boundaries; a match or optimizer step in progress may finish
after a soft deadline. A service watchdog provides the external execution limit.

Recovery includes models, optimizers, league identities, counters and RNG states.
Episodes restart; simulator internals are not restored exactly. Retention removes
only managed current-run recoveries: six recent and every 30th by default, plus
protected baseline, validation, latest and selected checkpoints. Preserve parent
runs because recovery can reference their baselines and selections.

For a graceful stop, signal the practice child and wait for a complete recovery
and summary. See [PRACTICE.md](PRACTICE.md) for initialization/resume commands.
Final-accessed runs require fresh initialization and evaluation schedules.

## Completed protocols

- [Native collection and timing](NATIVE_COLLECTION.md)
- [Shooting reward comparison](SHOOTING.md)
- [Aerial pilot](AERIAL_HANDOFF.md)
- [Overnight varied curriculum](OVERNIGHT_READY.md)
- [Matched drill allocation](CURRICULUM_STUDY.md)
- [Source-policy rehearsal](REHEARSAL_STUDY.md)

The corresponding `results/` directories retain original plans, raw assessments,
frozen selections and figures. `runs/` retains ignored weights and source snapshots.
Report and presentation build instructions are maintained in `reports/README.md`.
