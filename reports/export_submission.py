"""Package source/evidence/drafts plus selected inference weights, without caches."""

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/submission-20261201.zip"))
    parser.add_argument("--extra-selection", type=Path, action="append", default=[])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.exists():
        parser.error("Use a new archive path")
    rows = json.loads((root / "results/reward-study/frozen_selection.json").read_text())["selected"]
    selections = {f"{r['condition']}-seed-{r['training_seed']}": r for r in rows}
    for name, path in [
        ("playable", "results/playable-20261201/selection.json"),
        ("practice", "results/practice-native-20261201/selection.json"),
        ("shooting-control", "results/shooting-20261201/control/selection.json"),
        ("shooting-candidate", "results/shooting-20261201/candidate/selection.json"),
        *[(f"extra-{i}", str(p)) for i, p in enumerate(args.extra_selection)],
    ]:
        selections[name] = json.loads((root / path).read_text())
    files = set(
        subprocess.check_output(
            [
                "rg",
                "--files",
                "AGENTS.md",
                "README.md",
                "COMMANDS.md",
                "pyproject.toml",
                "uv.lock",
                "src",
                "native",
                "configs",
                "docs",
                "deployment",
                "tests",
                "results",
                "reports",
            ],
            cwd=root,
            text=True,
        ).splitlines()
    )
    files.update([".gitignore", ".python-version"])
    files = {
        f for f in files if not f.endswith((".so", ".pyc", ".zip")) and not Path(f).is_absolute()
    }
    portable = {}
    for name, selection in selections.items():
        checkpoint = Path(selection["checkpoint"]).resolve()
        relative = checkpoint.relative_to(root)
        digest = hashlib.sha256((checkpoint / "PPO_POLICY.pt").read_bytes()).hexdigest()
        if digest != selection["sha256"]:
            raise ValueError(f"Policy hash mismatch: {name}")
        portable[name] = {**selection, "checkpoint": str(relative)}
        for filename in ["PPO_POLICY.pt", "PPO_VALUE_NET.pt", "progress.json"]:
            if (checkpoint / filename).exists():
                files.add(str(relative / filename))
        files.add(str(checkpoint.parent.parent.relative_to(root) / "metadata.json"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": 1,
        "files": {},
        "portable_selections": list(portable),
        "note": "Selected inference weights and optional critic/progress only; no optimizer/RNG recovery state, meshes, native binaries, installed environments or training logs. Raw historical provenance paths unchanged.",
    }
    with zipfile.ZipFile(
        args.output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for name in sorted(files):
            path = root / name
            if path.is_symlink():
                raise ValueError(f"Unexpected symlink: {name}")
            manifest["files"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
            archive.write(path, name)
        for name, selection in portable.items():
            archive.writestr(
                f"portable_selections/{name}.json", json.dumps(selection, indent=2) + "\n"
            )
        archive.writestr(
            "SUBMISSION_README.txt",
            """Octane local submission draft bundle

Extract and run commands from the extracted repository root.
Install Python 3.11 and uv; run `uv sync --locked` and `uv run pytest -q`.
README.md documents fresh study reproduction; docs/DEVELOPMENT.md describes the
separate playable policy. Build native collection separately following
 docs/NATIVE_COLLECTION.md, or use the Python backend. No native binary or
collision meshes are bundled. Software dependencies retain their upstream licenses.

Report: reports/final_report.pdf. Slidev project: reports/presentation/.
Slides and timed speaker notes: reports/presentation/slides.md.
See reports/presentation/README.md for setup and export. These drafts require review.
Original raw results preserve this laptop's absolute provenance paths. For
portable inference, use the pointers under portable_selections/ while working
from this extracted root. The checkpoint layouts include their run metadata.
Weights are inference/fresh-initialization exports, not complete recovery states;
optimizer/RNG continuation requires the original local recovery checkpoints.
The archive manifest records checksums; no final game outcomes are regenerated.

Review the handout, contribution and AI statements, and final artifact list before
uploading. Creating this archive does not submit, publish, or back up the project
outside this laptop. The overnight job is not a completed result in this bundle.
""",
        )
        archive.writestr("SUBMISSION_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    with zipfile.ZipFile(args.output) as archive:
        assert archive.testzip() is None
    print(
        json.dumps(
            {
                "archive": str(args.output),
                "bytes": args.output.stat().st_size,
                "source_files": len(files),
                "selected_policies": len(portable),
            }
        )
    )


if __name__ == "__main__":
    main()
