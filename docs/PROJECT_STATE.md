# Project status

Updated December 2, 2026. All recorded training experiments are complete.

## Selected playable policy

The current candidate is the validation-selected rehearsal policy:

- Selection: `results/rehearsal-20261202/recommended_selection.json`.
- Checkpoint: `runs/rehearsal-20261202/rehearsal/checkpoints/50331648-validation-10`.
- Actor SHA256: `b6426bb32b4b79abbf73eacfbc7ab2dfcdceb2b265de16d1dadad11ef27eb94b`.
- Preserved previous selection: `results/overnight-20261201/selection.json`,
  SHA256 `70200f5296a351883de3cf2de3c3d2310c6f46926f00756c5f7d5e2d24462c65`.

Play against the selected candidate from the repository root:

```bash
uv run --project deployment/rlbot --locked python deployment/rlbot/run.py \
  --selection results/rehearsal-20261202/recommended_selection.json --play
```

Omit `--play` to watch against built-in All-Star. Add `--check` for a preflight
without launching the game. In an already installed environment, `--no-sync`
can replace `--locked` to skip dependency synchronization. Local weights and
run metadata are required; they are not included in Git.

`--self-play` instead watches two copies of the selected policy, one per team,
using `deployment/rlbot/self_play.toml`. It is mutually exclusive with `--play`.
Deployment config loading and selected-policy self-play preflight are checked
without launching Rocket League.

The rehearsal candidate passed checkpoint-hash, CPU-loading and RLBot match-config
checks. Prepared-shot performance does not establish reliable natural jumping,
full aerial flight, or a measured live-game win rate.

## Controlled reward study

The primary study compares simple and shaped rewards over paired training seeds
101, 102 and 103. Each run receives approximately four million agent transitions;
observations, actions, architecture, opponents and PPO settings are matched.
Validation selects among trained checkpoints near 100k, 500k, 2M and 4M transitions.
Step zero is diagnostic only. Selection freezes before final evaluation.

| Final metric, mean ± sample SD across three seeds | Simple | Shaped |
|---|---:|---:|
| Win rate | 25.00 ± 6.08% | 34.33 ± 22.94% |
| Goal difference per match | -2.680 ± 2.501 | -0.963 ± 1.890 |

Final evaluation contains 100 five-minute matches per selected policy, 600 total,
against the fixed chaser. Seed-level wins are 32/22/21 for simple and 50/45/8 for
shaped. Goal difference improves in all three pairs, but win rate falls for seed
103. These are descriptive results, not significance or broad-strength claims.

Authoritative evidence:

| Path | Contents |
|---|---|
| `results/reward-study/study_summary.json` | Aggregate results and limitations |
| `results/reward-study/test_results.csv` | Seed-level final results |
| `results/reward-study/frozen_selection.json` | Selected checkpoints, hashes and schedule |
| `results/reward-study/evaluations/` | Raw final matches and schedules |
| `results/reward-study/learning_curve.csv` | Validation checkpoint results |
| `runs/reward-study/manifest.json` | Exact run and checkpoint paths |
| `results/study_plan.json` | Declared budget and protocol |

The source TOMLs retain one-million-step pilot defaults; the main study uses the
recorded four-million-step CLI override. Training took about 40.9 minutes; the
complete workflow took about 56.4 minutes. All final schedules are consumed.

## Development experiments

Development is a separate, single-lineage engineering track. Its changed
observations, architecture, rewards and opponents must not be pooled with the
controlled study as additional independent seeds.

| Experiment | Evidence directory | Result |
|---|---|---|
| Initial playable policy | `results/playable-20261201/` | 10W/6L/8D over 24 final matches; live contact and scoring observed |
| Native practice | `results/practice-native-20261201/` | Selected 17W/3L/4D versus source 13W/5L/6D |
| Shooting reward comparison | `results/shooting-20261201/` | Existing reward plus shooting starts outperformed added contact-quality reward |
| League/low-interception pilots | `results/league-pilots-20261201/` | Both arms retained source selection; no airborne-contact improvement |
| Ground stability soak | `results/stability-soak-20261201/` | Selected 20W/2L/2D versus source 16W/5L/3D |
| Jump imitation bootstrap | `results/jump-bootstrap-20261201/` | Narrow jump behavior learned, ground/match regression rejected |
| Aerial PPO pilot | `results/aerial-ppo-20261201/` | Prepared jumps learned; strict ground-retention gate failed |
| Jump/ground balance trial | `results/aerial-balance-20261201/` | Match gate failed; ground source retained |
| Overnight varied curriculum | `results/overnight-20261201/` | 69W/2L/1D versus initialization 52W/9L/11D |
| Drill allocation comparison | `results/curriculum-20261202/` | Neither arm retained classic jumping; both selected source |
| Source-policy rehearsal | `results/rehearsal-20261202/` | Eligible update retained jumping; modest final match gains |

Additional repair, diagnostic and smoke artifacts remain in `results/` and ignored
`runs/`. Their original plans, source snapshots and selection records retain the
full protocols. Smoke outcomes establish functionality, not playing strength.

### Overnight varied curriculum

Completed 1,435,681,664 joint transitions and 394,998 optimizer steps in 7h49m.
Validation selected the 285,507,584-transition checkpoint. Fresh final evaluation
recorded 69W/2L/1D over 72 matches versus initialization 52W/9L/11D. Later training
lost classic airborne behavior, so the latest checkpoint was not selected.
Qualitative live observations include scoring and occasional jumps; an unfinished
All-Star match reached 3–3. No completed All-Star matchup win rate was measured.
See [OVERNIGHT_READY.md](OVERNIGHT_READY.md) for the archived protocol.

### Matched drill allocation

Both arms completed 335,544,320 joint transitions; six versus 16 of 64 arenas used
jump drills. Total workflow: 4h05m. Every trained validation candidate failed the
classic airborne-retention gate, with 0–2/16 contacts versus source 16/16.
The latest control nevertheless won 11/12 validation matches against the source.
This illustrates a tradeoff between measured match outcomes and skill retention;
it is not independent final evidence of that actor's strength.

Both frozen selections retained identical source weights. Their identical final
62W/9L/1D results therefore are not independent replications or assessments of the
latest trained actors. See [CURRICULUM_STUDY.md](CURRICULUM_STUDY.md).

### Source-policy rehearsal

Both arms completed 251,658,240 joint transitions and 69,141 optimizer steps.
The 3h12m workflow finished at approximately 20:19 Central, before its 21:30 cutoff.
Ordinary PPO retained its initialization; rehearsal selected an eligible 50.3M
update. Both choices and the preferred candidate froze before final evaluation.

| Fresh final assessment | Source / selected control | Selected rehearsal |
|---|---:|---:|
| Complete matches, W/L/D | 58/9/5 | 59/7/6 |
| Mean goal difference | +11.847 | +12.000 |
| Chaser, W/L/D | 23/0/1 | 24/0/0 |
| Against initialization, W/L/D | 11/9/4 | 11/7/6 |
| Classic airborne goals | 32/32 | 32/32 |
| Ground shooting goals | 48/48 | 48/48 |
| Varied airborne contacts | 32/32 | 32/32 |
| Varied airborne goals | 18/32 | 19/32 |

Every evaluated ordinary-PPO update had 0/16 classic airborne contacts; every
rehearsal update retained 16/16. Final match gains are modest and conditional on
one paired training seed and a limited opponent pool. The source is also a league
anchor, not an unseen opponent. See [REHEARSAL_STUDY.md](REHEARSAL_STUDY.md).

Final evidence includes `summary.json`, `recommendation.json`, frozen selections,
raw matches/skill trials, `match_outcomes.csv`, `skill_summary.csv`,
`comparison.pdf` and `validation_curves.pdf` in the rehearsal results directory.

## Implementation and reproducibility

- Python 3.11 and dependencies are pinned in `uv.lock`; use `uv`.
- Historical policies use 92 inputs and 256×256 networks. Development uses
  `relative_v1`, 103 inputs and 512→512→256 actor/critic networks.
- Preserve the 90-action hash, eight-tick repeat and simulator input delay.
  `policy.py` validates contracts; `observations.py` defines the relative encoder.
- `train.py` integrates the pinned learner through scoped hooks and `_learn()`;
  do not edit installed upstream source or update dependencies incidentally.
- `octane-develop` starts fresh. `octane-practice --initialize` loads actor/critic
  with fresh optimizers; `--resume` restores optimizer, league and RNG state.
  Simulator episodes restart on resume; continuation is not bit-identical.
- A final-accessed namespace cannot resume as an untouched experiment. Use fresh
  initialization, output paths, seeds and schedules for new work.
- Native collection is optional. Source/binary checksums are enforced. Measured
  collection throughput was about 110k versus 19.6k joint transitions/s at 64
  arenas; the 5.64× ratio excludes PPO and is not an end-to-end speedup.
- `runs/`, environments, native binaries and caches are ignored. Keep model
  weights and large logs out of Git. Preserve result manifests and frozen hashes.

## Verification and maintenance

Appendix scope: report appendix now covers only the controlled reward study,
its saved scores, selections, raw matches, table/figure scripts and rerun
commands. Removed overnight/rehearsal/native reference entries from the appendix;
underlying evidence files are preserved. PDF rebuilt and page limit checked.

Documentation visibility: `.gitignore` now includes Markdown files in `docs/`
while ignoring other local files there. Build/protocol documents referenced by
the report and command guide are part of the submission source. Verified all
ten current Markdown docs are visible to Git; temporary docs logs stay ignored.

Report wording pass: simplified jargon and formal phrasing in the abstract,
methods explanation, development analysis and limitations in `final_report.tex`.
Clarified that defensive distance is measured on the ground plane. Numerical
tables and Robert's AI disclosure are unchanged. Rebuilt PDF without warnings;
main text/required statements still end on page four, references on page five.

Report editor-build fix: `final_report.tex` uses `\graphicspath` for both
`figures/` and `reports/figures/`, so builds work from the editor's `reports/`
working directory and the repository root. Robert's revised AI disclosure was
preserved. Both build locations passed without LaTeX warnings; report remains
five pages with required statements on page four and references on page five.

PowerPoint export (December 2): created
`reports/presentation/presentation.pptx` with four rendered slides,
speaker notes and embedded `selfplay.mp4`. A temporary export copy reduced the
approach Mermaid scale from 0.56 to 0.46 to fit its footer; source unchanged.
Used Slidev's PPTX exporter and temporary python-pptx tooling for video insertion;
project dependency manifests unchanged. Visually inspected approach/demo renders;
verified ZIP integrity, four slides/notes and byte-identical embedded video.
Desktop PowerPoint playback remains unverified.

Export follow-up: checked official Slidev documentation and installed exporter;
both PPTX modes rasterize videos, so neither supplies native video embedding.
LibreOffice 26.2 headless import recognizes the existing PPTX video as a media
object. Saved `reports/presentation/presentation.odp` as an Impress
fallback; verified four slides, ZIP integrity and byte-identical embedded MP4.
GStreamer decoded the source clip successfully. Interactive slideshow playback
in Impress and PowerPoint remains unverified; editing mode shows a poster frame.

Submission documentation: `README.md` is the concise install/data/reproduction
entry point; the previous full README is preserved in `COMMANDS.md` and included
by `reports/export_submission.py`. `reports/summarize_results.py` regenerates
both controlled-study tables from the saved CSV (or a new CSV argument), and
`reports/generate_figures.py` regenerates the paired-seed report figure.
Table output matches the report. Figure generation was checked in a temporary
workspace without changing recorded evidence; README local links and reproduction
CLI arguments were checked. No new training or final evaluation was launched.

Report: `reports/final_report.tex`/`.pdf` follow the solo template, with four
main-text pages including required statements and references/appendix on page
five. First-person prose separates the three-seed comparison from native,
overnight and rehearsal work. The template is unchanged. LaTeX builds beside
sources in `reports/`; temporary files are ignored and no `reports/build/` is
used. Report previously built without warnings or overfull/underfull boxes.

Presentation: `reports/presentation/` is a four-slide Slidev project with pinned
npm dependencies and a lockfile, local fonts, white/blue styles in `style.css`,
a grouped Mermaid actor/critic diagram and reward table, paired-seed result
figure and short takeaway, and final-bot video/next steps. The study architecture
and later demo architecture are distinguished. `selfplay.mp4` is 45.03 seconds
(H.264, 1280×800) and bundled by the build; notes budget about 10 seconds of it
within a 130-second talk. `npm run build` passed. `npm run dev` previews locally;
PDF export requires optional `playwright-chromium` and has not been checked.
Browser preview in this sandbox was unavailable because opening a local listening
socket was denied. Dependencies, build output and caches are ignored by Git.

Latest review: 100 root tests passed with one skip; lint and format checks passed
for `src`, `tests` and `deployment/rlbot`. The new table script also passed lint
and format checks. This is not a new full native/GPU/deployment validation.
Final submission archive contents, selected-weight exports and upload still need
checking before submission.

Repository cleanup consolidated obsolete status notes, refreshed current-policy
commands and removed conversational wording from maintained documentation. Python
metadata strings were wrapped without changing their syntax trees; the shared
rehearsal-KL calculation was extracted without changing the loss. Shell launchers
were reformatted, and `.clang-format` now defines the native style.

The native collector's executable tokens were unchanged by formatting. It was
rebuilt against the same pinned RocketSim revision. The original binary, source
and manifest remain in `runs/cleanup-native-20261202/`, alongside
`verification.json` for the cleanup checks. Historical result manifests retain
their original build hashes; the current ignored `_native_build.json` describes
the rebuilt collector.

Verification after cleanup: **100 root tests passed**, one sandbox CUDA skip;
**14 deployment tests passed**; both native CPU/CUDA PPO checks passed with host
GPU access. Python lint/format, C++ formatting, shell syntax, local documentation
links, the 1,000-step simulator smoke and selected-policy RLBot preflight passed.
Frozen experiment configs/results and 12 selected actor hashes were verified.
`reports/` was excluded from editing. No new training experiment was launched.

Git ignore rules retain the controlled reward study, overnight results, final
rehearsal comparison, native benchmark and required historical selection manifests.
Other exploratory/smoke results, training metrics, replay copies, local weights,
caches and temporary artifacts stay local. No artifacts were deleted. The retained
results occupy about 3.39 MiB across 131 files, versus 120.59 MiB of local results;
23 representative include/exclude checks passed. Source, tests, frozen configs
and final report outputs remain eligible for version control. Markdown documents
under `docs/` are now also eligible; other local docs artifacts stay ignored.

The repository has no initial commit; untracked files are project content.
Do not discard them or assume a remote backup exists. Recheck Git state before
editing. Keep `reports/` separate from code maintenance and preserve existing
report edits. Quantitative live-game evaluation and full 3D replay playback remain
outside the completed simulator assessments.
