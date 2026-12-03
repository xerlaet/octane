# Rocket League 1v1 Bot presentation

A four-slide Slidev deck targeting about 2 minutes 10 seconds, including a
roughly 10-second gameplay clip. It covers the question, a box-and-arrow
actor/critic diagram and reward table on one approach slide, a results figure with one short takeaway on the
results slide, then a final-bot demo and next steps. Surprise and limitations
are covered in the results slide's speaker notes. The diagram
describes the controlled study; the demo identifies the later development
bot's larger network.

The final slide embeds `selfplay.mp4` with playback controls. The video is
bundled automatically by the build. Play a roughly 10-second excerpt during the
talk to leave time for next steps.

Edit `slides.md`; speaker notes are in HTML comments below each slide.
The exported PowerPoint is `presentation.pptx`: four slides with speaker
notes and the gameplay video embedded on the final slide. Slide content is
rendered as images to preserve the theme; text and diagrams are not individually
editable. The PowerPoint copy uses a slightly smaller approach diagram so its
experiment-setup footer fits. The Slidev source is unchanged. Video packaging was
verified; playback in desktop PowerPoint still needs a local check.

Slidev's `npx slidev export slides.md --format pptx` exports slides as images;
`--format pptx-editable` also rasterizes videos. Neither mode embeds playable
video automatically (see https://sli.dev/guide/exporting). The video in this PPTX
was added after export. LibreOffice 26.2 imports it as a media object, and the
local GStreamer backend successfully decoded the clip. In editing mode, select
the video and use Play on the Media Playback toolbar. Slideshow playback still
needs an interactive check. `presentation.odp` is an additional native
Impress copy with the same embedded video, verified after headless conversion.

The custom white/blue theme lives in `style.css`; Mermaid colors are configured
in the frontmatter of `slides.md`. Fonts are local, so no font download is needed.

From this folder, using Node.js 22.12+ and npm:

```bash
npm ci
npm run dev
```

The local preview opens at http://localhost:3030. Slidev's presenter view shows
speaker notes. To build a static copy:

```bash
npm run build
```

The generated `dist/` folder is ignored by Git. To export a PDF, first install
Slidev's optional export dependency and Chromium:

```bash
npm install --save-dev playwright-chromium
npm run export
```

The exported `octane-presentation.pdf` stays visible to Git. Dependencies and
build caches are ignored; keep `package.json`, `package-lock.json`, and `slides.md`.

Results come from `../final_report.tex` and `results/reward-study/` at the
repository root. The figure in `public/paired_seeds.png` is copied from
`../figures/paired_seeds.png`, generated from
the saved final scores by `../generate_figures.py`. The short talk focuses on
the controlled reward study, followed by the later bot demo.

Slidev documentation: https://sli.dev/guide/ and https://sli.dev/guide/exporting
