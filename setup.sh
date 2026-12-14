#!/usr/bin/env bash
# Makes this folder's Python environment (.venv) with CUDA PyTorch for the
# NVIDIA GPU it sees, and the backend's packages. No sudo, and nothing outside
# this folder changes: the downloads stay in .cache/, and a Python it may have
# to fetch in .tools/. Run it once, on the machine itself; on a Slurm cluster
# inside a job that has a GPU (README.md). About 10 GB.
#
#   ./setup.sh          for the NVIDIA GPU here
#   ./setup.sh --cpu    for a machine without one (maps are much slower)
set -euo pipefail
cd "$(dirname "$0")"
HERE="$PWD"

CPU=0
for arg in "$@"; do
  case "$arg" in
    --cpu) CPU=1 ;;
    *) echo "Unknown option: $arg (the only one is --cpu)" >&2; exit 1 ;;
  esac
done

if [ ! -f backend/app/main.py ]; then
  echo "backend/ is missing next to this script: copy the whole backend-only folder." >&2
  exit 1
fi

export PIP_CACHE_DIR="$HERE/.cache/pip" UV_CACHE_DIR="$HERE/.cache/uv" UV_PYTHON_INSTALL_DIR="$HERE/.tools/python"
VENV="$HERE/.venv"
PY="$VENV/bin/python"

# -- The GPU and what its driver runs -----------------------------------------
DRV=""
CC=""
if [ "$CPU" -eq 0 ]; then
  if nvidia-smi -L >/dev/null 2>&1; then
    DRV="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA\( UMD\)\? Version: \([0-9]\+\)\.\([0-9]\+\).*/\2 \3/p' | head -n 1 || true)"
    CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)"
  fi
  if [ -z "$DRV" ]; then
    cat >&2 <<'EOF'
No NVIDIA GPU is visible here (nvidia-smi finds none).
On a Slurm cluster, run this inside a job that has a GPU, for example:
  srun -p gpu-interactive --gres=gpu:1 -c 8 --mem=32G -t 2:00:00 --pty bash
then ./setup.sh again (README.md, step 2). For a machine without a GPU: ./setup.sh --cpu
EOF
    exit 1
  fi
  echo "[OK] GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1) (driver runs CUDA ${DRV/ /.})"
fi

# -- Python 3.11 to 3.13 ------------------------------------------------------
find_python() {
  local cand ver
  for cand in "${AGROTWIN_PYTHON:-}" python3.12 python3.11 python3.13 python3 python; do
    [ -n "$cand" ] && command -v "$cand" >/dev/null 2>&1 || continue
    ver="$("$cand" -c 'import sys; print("%d %d" % sys.version_info[:2])' 2>/dev/null || true)"
    case "$ver" in
      "3 11" | "3 12" | "3 13") command -v "$cand"; return 0 ;;
    esac
  done
  return 1
}

if [ ! -x "$PY" ]; then
  if BASE="$(find_python)"; then
    echo "== Python environment from $BASE ($("$BASE" --version 2>&1)) =="
    "$BASE" -m venv "$VENV"
  else
    # this machine's own Python is too old (Rocky Linux 8 has 3.6): uv brings one
    UV="$(command -v uv || true)"
    if [ -z "$UV" ]; then
      UV="$HERE/.tools/uv/uv"
      if [ ! -x "$UV" ]; then
        echo "== No Python 3.11-3.13 here: getting uv, which brings one (into .tools/) =="
        curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$HERE/.tools/uv" sh
      fi
    fi
    echo "== Python environment (Python 3.12, from uv) =="
    "$UV" venv --seed --python 3.12 "$VENV"
  fi
fi
"$PY" -m pip install --upgrade pip -q

nv_libs() {  # the NVIDIA libraries inside the environment
  "$PY" -c "import glob,site;print(':'.join(p for sp in site.getsitepackages() for p in sorted(glob.glob(f'{sp}/nvidia/*/lib'))))" 2>/dev/null || true
}

gpu_works() {  # a sum on the GPU: a PyTorch without this GPU's architecture says "available", then fails
  local libs
  libs="$(nv_libs)"
  LD_LIBRARY_PATH="${libs}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$PY" -c \
    "import torch, sys; sys.exit(0 if torch.cuda.is_available() and float((torch.ones(8, device='cuda') * 2).sum()) == 16.0 else 1)" \
    >/dev/null 2>&1
}

# The PyTorch CUDA builds this driver runs, newest first (the same choice as
# AgroTwin's setup.sh). CUDA 13 dropped GPUs older than compute capability 7.5.
cuda_tags() {
  local drv cc ccn=0 builds="" tmp t n
  drv=$(( ${DRV% *} * 100 + ${DRV#* } ))
  cc="$CC"
  if [ -n "${AGROTWIN_CUDA_TAG:-}" ]; then
    echo "$AGROTWIN_CUDA_TAG"
    return 0
  fi
  tmp="$(mktemp -d)"
  if curl -fsSL --retry 2 --max-time 120 -o "$tmp/torch.html" https://download.pytorch.org/whl/torch/ \
    && curl -fsSL --retry 2 --max-time 120 -o "$tmp/torchvision.html" https://download.pytorch.org/whl/torchvision/; then
    builds="$("$PY" - "$tmp" <<'PYCODE' 2>/dev/null || true
import platform, re, sys
from pathlib import Path

cp = f"cp{sys.version_info[0]}{sys.version_info[1]}"
arch = {"amd64": "x86_64", "arm64": "aarch64"}.get(platform.machine().lower(), platform.machine().lower())

def builds(pkg):
    html = (Path(sys.argv[1]) / f"{pkg}.html").read_text(errors="replace")
    return set(re.findall(rf"{pkg}-\d[^\"#/]*?%2B(cu\d+)-{cp}-{cp}-[^\"#/]*?_{arch}\.whl", html))

number = lambda tag: int(tag[2:-1]) * 100 + int(tag[-1])  # cu134 -> 1304
print(" ".join(sorted(builds("torch") & builds("torchvision"), key=number, reverse=True)))
PYCODE
)"
  fi
  rm -rf "$tmp"
  [ -n "$builds" ] || builds="cu130 cu128 cu126 cu124 cu121 cu118"  # offline: builds known to exist
  if [[ "$cc" =~ ^([0-9]+)\.([0-9])$ ]]; then
    ccn=$(( BASH_REMATCH[1] * 10 + BASH_REMATCH[2] ))
  fi
  for t in $builds; do
    [[ "$t" =~ ^cu([0-9]+)([0-9])$ ]] || continue
    n=$(( BASH_REMATCH[1] * 100 + BASH_REMATCH[2] ))
    [ "$n" -le "$drv" ] || continue
    if [ "$ccn" -gt 0 ] && [ "$ccn" -lt 75 ] && [ "$n" -ge 1300 ]; then
      continue
    fi
    printf '%s ' "$t"
  done
}

# -- PyTorch, then the backend's packages ------------------------------------
if [ "$CPU" -eq 1 ]; then
  echo "== PyTorch for the processor =="
  "$PY" -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4" "torchvision>=0.19"
elif gpu_works; then
  echo "[OK] CUDA PyTorch is already installed and runs on the GPU"
else
  read -r -a TAGS <<< "$(cuda_tags)"
  if [ "${#TAGS[@]}" -eq 0 ]; then
    echo "ERROR: this NVIDIA driver runs only CUDA ${DRV/ /.}, too old for PyTorch: the driver needs an update (admin)." >&2
    exit 1
  fi
  OK=0
  for tag in "${TAGS[@]:0:2}"; do  # the best build, then the next older one
    echo "== CUDA PyTorch ($tag): a few GB =="
    "$PY" -m pip uninstall -y -q torch torchvision >/dev/null 2>&1 || true
    "$PY" -m pip install --index-url "https://download.pytorch.org/whl/$tag" "torch>=2.4" "torchvision>=0.19"
    if gpu_works; then
      OK=1
      break
    fi
    echo "[WARN] PyTorch $tag installed, but it cannot run on this GPU."
  done
  if [ "$OK" -eq 0 ]; then
    echo "ERROR: no PyTorch build ran on this GPU - see the messages above." >&2
    exit 1
  fi
  echo "[OK] CUDA PyTorch runs on the GPU"
fi

echo "== The backend's packages =="
"$PY" -m pip install -r backend/requirements.txt

echo "== Checking the backend =="
( cd backend && "$PY" -c "import app.services.mosaic_service, app.services.analysis_service, app.services.tile_service, app.services.band_ortho_service, app.services.gcp_service" )
"$HERE/make-map.sh" --list >/dev/null

echo
echo "Ready. Make a flight's map (README.md):"
echo "  ./make-map.sh --photos /path/to/the/photo/folder --field \"Field name\""
