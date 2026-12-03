#!/usr/bin/env bash
set -euo pipefail
octane_root="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$octane_root"
# This script starts real training. It is intentionally not run by preparation.
systemd-run --user \
  --unit=octane-overnight-20261201 \
  --working-directory="$octane_root" \
  --property="StandardOutput=append:$octane_root/runs/overnight-20261201.log" \
  --property="StandardError=append:$octane_root/runs/overnight-20261201.log" \
  --property=RuntimeMaxSec=28920 \
  --property=TimeoutStopSec=90 \
  --setenv=OMP_NUM_THREADS=1 \
  --setenv=OPENBLAS_NUM_THREADS=1 \
  --setenv=PYTHONUNBUFFERED=1 \
  /usr/bin/systemd-inhibit --what=sleep --mode=block --who=Octane \
  --why="Eight-hour Octane training" \
  "$octane_root/.venv/bin/python" -m octane.overnight \
  --plan "$octane_root/configs/overnight-ready-20261201.json" --run
