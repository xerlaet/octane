# Octane in Rocket League (RLBot v5)

The adapter runs an existing Octane PPO checkpoint in a standard **offline soccar
1v1** match. It uses CPU inference, versioned observations (92 historical values
or 103 `relative_v1` values), the same 90-action lookup table,
eight-physics-frame action holds, and an Octane
car body. No retraining or model export is required.

The current candidate is
`results/rehearsal-20261202/recommended_selection.json`. Previous selections remain
available for regression checks. Live contact, scoring and occasional jumps were
observed with earlier development policies; a quantitative actual-game win rate
has not been measured. See [project status](../../docs/PROJECT_STATE.md).

## This machine

Rocket League is installed through Flatpak Heroic at
`~/Games/Heroic/rocketleague`. Both match configs select `Custom` + `heroic`, the
[documented v5 Heroic launcher](https://wiki.rlbot.org/v5/botmaking/config-files/).
The local installation uses Proton-CachyOS-latest. Close an ordinary Rocket League
session before starting RLBot so the game launches with the required offline
integration arguments.

From the **repository root**, check everything without launching:

```bash
uv run --project deployment/rlbot --locked python deployment/rlbot/run.py \
  --selection results/rehearsal-20261202/recommended_selection.json --check
```

When you want to watch Octane against the game's built-in All-Star bot:

```bash
uv run --project deployment/rlbot --locked python deployment/rlbot/run.py \
  --selection results/rehearsal-20261202/recommended_selection.json
```

To play against Octane yourself instead:

```bash
uv run --project deployment/rlbot --locked python deployment/rlbot/run.py \
  --selection results/rehearsal-20261202/recommended_selection.json --play
```

To watch the **scripted evaluation ball chaser** against All-Star:

```bash
uv run --project deployment/rlbot --locked python deployment/rlbot/run.py --scripted
```

To watch two copies of the selected policy play each other:

```bash
uv run --project deployment/rlbot --locked python deployment/rlbot/run.py \
  --selection results/rehearsal-20261202/recommended_selection.json --self-play
```

Both teams load the same selection with separate controller state. `--self-play`
and `--play` are mutually exclusive. Add `--check` to validate without launching.

Add `--play` to play against the chaser, or `--check` to validate without launching.
This reuses `octane.opponents.BallChaser` (`ball_chaser_v1`) and the same packet
conversion, action mapping, and eight-tick timing as the PPO bot. It drives toward
the ball, steers left/right, and boosts when aligned and far away; it does not jump.
It loads no checkpoint and does not require study weights. `--scripted` cannot be
combined with `--condition` or `--seed`; `--condition simple` selects the trained
simple-reward PPO model, not the script. Both modes appear as `Octane` in-game;
the terminal reports the chosen controller explicitly.

`--check` is read-only. Watch and play commands start RLBotServer and Rocket League,
restart the local exhibition, and run one match. Ctrl-C stops the RLBot session.
The watch configuration has two bots and no human car; use the game's spectator
camera controls. The play configuration puts the human on blue and Octane on
orange. Goal replays and native match replay saving are enabled.

Without an explicit selection, the legacy default is **shaped seed 101, checkpoint 4000448**, picked from the frozen selection
by validation win rate, then validation goal differential, then lower training
seed. This is the same validation-selected example used in the study's shaped
browser replay. Final test outcomes are not consulted. Choose another frozen model:

```bash
uv run --project deployment/rlbot --locked python deployment/rlbot/run.py --condition simple
uv run --project deployment/rlbot --locked python deployment/rlbot/run.py --condition shaped --seed 102
```

For trained mode, the runner resolves paths from `results/reward-study/frozen_selection.json`,
checks checkpoint SHA-256 and finite CPU model weights before launch, and writes
an ignored local `selected_policy.json` for the bot process. Checkpoints and their
run-level `metadata.json` must still exist. A fresh clone does not contain weights.
Use the runner to select a policy before importing `bot.toml` into an external GUI.
Avoid simultaneous launchers sharing the same selected-policy file.

## Development models

The shared loader also supports the `relative_v1` (103-input) models trained by
`octane-develop`. Its spatial encoder is shared by simulation and RLBot, and the
loader verifies observation/action versions before loading weights.

```bash
uv run --project deployment/rlbot --locked python deployment/rlbot/run.py \
  --selection results/playable-20261201/selection.json --check
```

Omit `--check` to launch, or add `--play` for human versus bot. An explicit
`--checkpoint /absolute/path/to/checkpoint` is also supported. The selection
manifest verifies the saved model hash. An explicit path verifies the model
contract and finite weights but has no external expected hash. These options
cannot be combined with study `--condition`/`--seed` selection or `--scripted`.
Read [the development protocol](../../docs/DEVELOPMENT.md) for training details.

## Installation and checks

Deployment has its own Python 3.11 environment and lockfile. The main project's
training environment and lockfile are unchanged. RLBot is pinned to `2.0.0b57`,
flatbuffers to `0.19.0` in the deployment lockfile, and PPO to the study's Git revision.

```bash
uv sync --project deployment/rlbot --locked
uv run --project deployment/rlbot --locked python deployment/rlbot/install_server.py
uv run --project deployment/rlbot --locked python -m pytest -q deployment/rlbot/test_runtime.py
uv run pytest -q
uv run ruff check src tests deployment/rlbot
uv run ruff format --check src tests deployment/rlbot
```

The installer only downloads the official Linux `RLBotServer` release `v5.0.0`
to ignored `deployment/rlbot/bin/`, verifies its pinned SHA-256, and marks it
executable. It does not run anything. The binary is already installed on this
machine. `--server /absolute/path/RLBotServer` overrides the default server path;
custom binaries are checked for existence/executable permission but have no
pinned checksum. No GUI is required by this adapter.

If launching stalls, inspect the terminal's server/Heroic errors. The runner
allows 180 seconds for initial game packets (`--timeout` changes this). Verify
Heroic can launch the game normally, then close that ordinary session and retry
through RLBot. Authentication prompts or Flatpak launcher issues need resolving
in Heroic. For Steam or standalone Legendary installations, change the `[rlbot]`
launcher settings in both match TOMLs according to the official documentation.

## Transfer details and limits

- The adapter remaps pad indices by XY coordinates (5uu tolerance, unique mapping)
  and rejects layouts other than the standard 34-pad arena. RLBot actor heights
  (~0.082/8) differ from RLGym pickup heights (70/73) and do not identify pads. It requires one ball and one player per team.
- Orange inversion, normalization, car orientation, pad timers, boost, demo timer,
  and jump/dodge flags feed the same RLGym `DefaultObs` as simulation. Tests compare
  full blue and orange observations with nonzero physics and asymmetric pad timers.
- RLBot exposes last button input rather than the engine's continuous handbrake
  value. We estimate that ramp (5/s on, 2/s off) and minimum boost duration (0.1s).
  Air time after a jump uses `dodge_timeout`; expired timers are estimated. These
  are explicit transfer approximations, not exact simulator-state reconstruction.
- Inference occurs at most once per eight physics frames using `frame_num`, with
  no repeated inference on duplicate packets. Missing packets can lengthen holds;
  the game must deliver updates promptly. No extra artificial input delay is added:
  transport/game input latency remains to be measured against training's one-tick
  delay. Set a stable frame rate of at least 120 FPS for the eventual game test.
- Countdown, pause, replay and end phases send neutral controls and reset timing.
  Demolished cars send neutral controls. Unsupported packets or policy errors log
  an exception and latch neutral controls until the bot process restarts.
- Actual-game All-Star/human opponents differ from the study's scripted ball chaser.
  The game's match rules also differ from the simplified evaluation protocol.
  This is a deployment demonstration; no actual-game strength or sim-to-game
  transfer result has been established.

Sources: [RLBot v5 Python interface](https://github.com/RLBot/python-interface),
[packet schema](https://github.com/RLBot/flatbuffers-schema/blob/master/schema/gamedata.fbs),
[Linux support](https://wiki.rlbot.org/v5/framework/operating-system-support/),
[official server release](https://github.com/RLBot/core/releases/tag/v5.0.0).
