#!/usr/bin/env bash
# Makes a flight's map in the terminal (backend/scripts/make_map.py; --help
# lists every option):
#   ./make-map.sh --photos /work/me/DJI_202606031442_013 --field "60 ft"
#   ./make-map.sh --list
#   ./make-map.sh --show <flight id>
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$HERE/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "Run ./setup.sh once first (see README.md)." >&2
  exit 1
fi

# The NVIDIA libraries inside the environment, as AgroTwin's run.sh adds them
NV_LIBS="$("$PY" -c "import glob,site;print(':'.join(p for sp in site.getsitepackages() for p in sorted(glob.glob(f'{sp}/nvidia/*/lib'))))" 2>/dev/null || true)"
if [ -n "$NV_LIBS" ]; then
  export LD_LIBRARY_PATH="$NV_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# A Slurm job may use fewer cores than the machine has: GDAL then uses those
export GDAL_NUM_THREADS="${GDAL_NUM_THREADS:-$(nproc)}"

exec "$PY" "$HERE/backend/scripts/make_map.py" "$@"
