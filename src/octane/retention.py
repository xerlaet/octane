"""Retention only for explicitly managed recovery checkpoints in the current run."""

import json
import re
import shutil
from pathlib import Path


def prune_recoveries(root, keep_recent=6, keep_every=30, protected=()):
    root = Path(root).resolve()
    if not json.loads((root / "metadata.json").read_text()).get("retention_managed"):
        raise ValueError("Retention requires an explicitly managed run")
    parent = root / "checkpoints"
    protected = {Path(p).resolve() for p in protected if p is not None}
    if (root / "latest.json").exists():
        protected.add(Path(json.loads((root / "latest.json").read_text())["checkpoint"]).resolve())
    records = []
    for path in parent.iterdir():
        if (
            path.is_symlink()
            or not path.is_dir()
            or not re.fullmatch(r"\d+-recovery-\d+", path.name)
        ):
            continue
        if not (path / "manifest.json").is_file():
            continue
        progress = json.loads((path / "progress.json").read_text())
        sequence = progress.get("recovery_sequence")
        if isinstance(sequence, int) and sequence > 0:
            records.append((sequence, path))
    records.sort()
    keep = {p for _, p in records[-keep_recent:]} if keep_recent else set()
    removed = []
    for sequence, path in records:
        if (
            path in keep
            or path.resolve() in protected
            or (keep_every and sequence % keep_every == 0)
        ):
            continue
        shutil.rmtree(path)
        removed.append(path.name)
    return removed
