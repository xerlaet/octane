#!/usr/bin/env bash
set -euo pipefail
octane_root="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$octane_root"
octane_seconds="$("$octane_root/.venv/bin/python" - <<'PY'
from datetime import datetime, timezone

cutoff = datetime(2026, 12, 3, 3, 30, tzinfo=timezone.utc)
print(int((cutoff - datetime.now(timezone.utc)).total_seconds()))
PY
)"
if (( octane_seconds <= 0 )); then
  echo "The 9:30 p.m. Central cutoff has passed." >&2
  exit 1
fi
systemd-run --user \
  --unit=octane-rehearsal-20261202 \
  --working-directory="$octane_root" \
  --property="StandardOutput=append:$octane_root/runs/rehearsal-20261202.log" \
  --property="StandardError=append:$octane_root/runs/rehearsal-20261202.log" \
  --property="RuntimeMaxSec=$octane_seconds" \
  --property=TimeoutStopSec=30 \
  --setenv=OMP_NUM_THREADS=1 \
  --setenv=OPENBLAS_NUM_THREADS=1 \
  --setenv=MPLCONFIGDIR=/tmp/octane-rehearsal-mpl \
  --setenv=PYTHONUNBUFFERED=1 \
  /usr/bin/systemd-inhibit --what=sleep --mode=block --who=Octane \
  --why="Skill-retention experiment until 9:30 p.m. Central" \
  /bin/bash -c '
    "$1/.venv/bin/python" -m octane.curriculum_experiment \
      --run --plan "$1/configs/rehearsal-20261202.json" &&
    "$1/.venv/bin/python" -m octane.curriculum_report "$1/results/rehearsal-20261202"
  ' \
  octane-rehearsal "$octane_root"
