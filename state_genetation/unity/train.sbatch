#!/bin/bash
#SBATCH --job-name=tracker-laya
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=23:00:00
#SBATCH --output=state_genetation/runs/slurm-%x-%j.out
#
# Submit from the repo root after setup.sh, giving the handoff deadline in Eastern time:
#   sbatch -p <gpu-partition> state_genetation/unity/train.sbatch 2026-12-03T12:00
# Add sbatch options on the command line as needed (they override the lines above), e.g.
#   --constraint=a100   --time=12:00:00
#
# Runs prepare (re-verify only), pilot (measures this GPU; skipped once passed) and run.
# If the job ends early (time limit, preemption, node failure), submit the same command again:
# finished trials, the final fit and test predictions are reused.
set -euo pipefail
DEADLINE="${1:?usage: sbatch [options] state_genetation/unity/train.sbatch YYYY-MM-DDTHH:MM  (Eastern time)}"
export TZ=America/New_York        # the deadline is read in this zone whatever the node's clock says
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO"
[ -f state_genetation/train_tracker.py ] || { echo "submit from the repo root" >&2; exit 1; }
RUN_DIR="${RUN_DIR:-$REPO/state_genetation/runs/tracker-unity}"
source "${VENV:-$REPO/.venv}/bin/activate"

echo "job ${SLURM_JOB_ID:-?} on $(hostname) at $(date)  deadline $DEADLINE (America/New_York)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'; print(torch.__version__, torch.cuda.get_device_name(0))"

python -u state_genetation/train_tracker.py prepare --run-dir "$RUN_DIR"
python -u state_genetation/train_tracker.py pilot --run-dir "$RUN_DIR"
python -u state_genetation/train_tracker.py run --run-dir "$RUN_DIR" --deadline "$DEADLINE"
