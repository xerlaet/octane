# Final submission drafts

- `final_report.pdf` / `final_report.tex`: solo report following the supplied template.
  Main text is four pages including contribution, reproducibility, and AI statements;
  references and appendix follow on page five.
- `presentation/`: four-slide Slidev talk with a network diagram, reward table, results figure,
  gameplay video and timed notes in `slides.md` (about 2 minutes 10 seconds).
- `figures/paired_seeds.pdf`: generated from saved historical test CSV, not estimated.

These are review drafts. Robert should confirm the claims, contribution/AI statements,
and course submission requirements before uploading. The original proposal, supplied
template, and handout are preserved. The report presents the controlled three-seed
reward study as its primary evidence; later bot development is exploratory. The revised report also covers the completed overnight run and source-policy
rehearsal comparison, with their single-lineage limitations. It uses a first-person
solo-project voice and retains the template layout and all required statements.

Build from the repository root with the already installed TeX toolchain:

```bash
MPLCONFIGDIR=/tmp/octane-mpl uv run --no-sync python reports/generate_figures.py
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=reports reports/final_report.tex
```

For the presentation, run `npm ci` followed by `npm run dev` from
`reports/presentation/`. See its README for static build and PDF export commands.

PDFs and temporary LaTeX files are written beside the sources in `reports/`,
matching the editor's output layout. Git keeps the PDFs, sources, bibliography,
and figures visible while ignoring LaTeX auxiliary files, logs, and SyncTeX data.
There is no separate report build directory.

Before submission, include the source/locked environment, configs, raw results,
and reproduction commands. Weights are in ignored local `runs/` directories and
are not automatically included in a code ZIP; either provide access or explain
fresh reproduction. All existing frozen selection paths point to this laptop.
The repo currently has no first commit or backup remote; do not assume an upload
or backup has happened. Submission due date in the handout: December 2, 11:59 PM.
The user's requested presentation length is 2.5 minutes.
