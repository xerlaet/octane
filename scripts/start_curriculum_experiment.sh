#!/usr/bin/env bash
set -euo pipefail
octane_root="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$octane_root"
systemd-run --user \
  --unit=octane-curriculum-20261202 \
  --working-directory="$octane_root" \
  --property="StandardOutput=append:$octane_root/runs/curriculum-20261202.log" \
  --property="StandardError=append:$octane_root/runs/curriculum-20261202.log" \
  --property=RuntimeMaxSec=19920 \
  --property=TimeoutStopSec=90 \
  --setenv=OMP_NUM_THREADS=1 \
  --setenv=OPENBLAS_NUM_THREADS=1 \
  --setenv=MPLCONFIGDIR=/tmp/octane-curriculum-mpl \
  --setenv=PYTHONUNBUFFERED=1 \
  /usr/bin/systemd-inhibit --what=sleep --mode=block --who=Octane \
  --why="Bounded matched curriculum experiment" \
  /bin/bash -c '
    "$1/.venv/bin/python" -m octane.curriculum_experiment \
      --run --plan "$1/configs/curriculum-20261202.json" &&
    "$1/.venv/bin/python" -m octane.curriculum_report "$1/results/curriculum-20261202"
  ' \
  octane-curriculum "$octane_root"
