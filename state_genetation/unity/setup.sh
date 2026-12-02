#!/bin/bash
# One-time Unity setup, run on a login node from the repo root (needs internet):
#   bash state_genetation/unity/setup.sh
# Creates a Python venv with CUDA PyTorch + laya 0.4.8, then runs `prepare`, which rebuilds the
# split from state_genetation/all_data.zip and downloads the pinned base model. Both are checked
# byte for byte against state_genetation/tracker_pin.json, so Unity trains on exactly the same
# data and base as the local run.
#
# Optional environment variables:
#   VENV=/path/to/venv     where to put the venv (default: <repo>/.venv)
#   PYTHON=python3.12      interpreter to build it from (default: python3; needs >= 3.10)
#   RUN_DIR=/path          run folder (default: <repo>/state_genetation/runs/tracker-unity)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV="${VENV:-$REPO/.venv}"
PYTHON="${PYTHON:-python3}"
RUN_DIR="${RUN_DIR:-$REPO/state_genetation/runs/tracker-unity}"

"$PYTHON" -c 'import sys; assert sys.version_info >= (3, 10), "need Python >= 3.10, got " + sys.version'
if [ ! -x "$VENV/bin/python" ]; then
    "$PYTHON" -m venv "$VENV"
fi
source "$VENV/bin/activate"
python -m pip install --upgrade pip
python -m pip install torch                       # Linux wheels from PyPI include CUDA
python -m pip install "laya==0.4.8" scikit-learn psutil
python -c "import torch, laya; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| laya', laya.__version__)"

mkdir -p "$REPO/state_genetation/runs"
cd "$REPO"
python -u state_genetation/train_tracker.py prepare --run-dir "$RUN_DIR"
echo
echo "Setup done. Submit the GPU job from the repo root, e.g.:"
echo "  sbatch -p <gpu-partition> state_genetation/unity/train.sbatch 2026-12-03T12:00"
