# Aerial pilot results

The aerial PPO pilot completed after recovery. Both original and resumed final
schedules are consumed; old pause/resume scripts are retained only as provenance.

Validation selected checkpoint
`runs/aerial-ppo-20261201/training/checkpoints/24516224-latest-14`, actor SHA256
`8877870cb062fa03340d6b807fb4c6345abb52431c6128f033cb0bade30c776f`.
Fresh final probes recorded 30/32 prepared airborne contacts, 28/32 airborne goals
and 38/48 ground goals, versus 0/32, 0/32 and 42/48 for the stronger ground source.
The strict ground-retention gate failed.

Ordinary-play diagnostics found zero jump presses in two 60-second matches.
Live observations likewise showed no jumping. The grounded-flag diagnostic ruled
out a simple reset-grounded explanation; prepared-shot success did not establish
natural jumping or full aerial play.

Evidence is in `results/aerial-ppo-20261201/`, including
`ordinary_jump_diagnostic.json` and `ground_flag_diagnostic.json`.
The completed varied-curriculum follow-up is documented in
[OVERNIGHT_READY.md](OVERNIGHT_READY.md). The current selection and subsequent
retention experiments are listed in [PROJECT_STATE.md](PROJECT_STATE.md).
