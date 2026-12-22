#!/bin/bash
#SBATCH --job-name=ft_lr2e6
#SBATCH --account=rai
#SBATCH --partition=rai-gpu-grn
#SBATCH --qos=rai-gpu-grn
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/ft_%A_%a.out
#SBATCH --error=logs/ft_%A_%a.err

# SUBMIT FROM A GRANITE LOGIN NODE -- notchpeak cannot see rai-gpu-grn.
#   sbatch --array=1-290%20 slurm/finetune_array.slurm
# One task = one fold: nh-run finetune, then nh-run evaluate on the new dir.

set -euo pipefail

REPO=/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
MANIFEST=${MANIFEST:-configs/ft_lr2e6_array_manifest.txt}
cd "$REPO"
mkdir -p logs

module load miniconda3/25.9.1
source "$(conda info --base)/etc/profile.d/conda.sh"   # required before activate
conda activate neuralhydrology

CFG=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")
if [[ -z "${CFG:-}" ]]; then
  echo "no manifest line ${SLURM_ARRAY_TASK_ID} in $MANIFEST" >&2
  exit 2
fi
NAME=$(basename "$CFG" .yml)
echo "[$(date -Is)] task ${SLURM_ARRAY_TASK_ID}  ${NAME}"
echo "  config: $CFG"

# --- idempotence: skip a fold that already finished -------------------------
EXISTING=$(ls -d runs/${NAME}_* 2>/dev/null | tail -1 || true)
if [[ -n "$EXISTING" ]] && compgen -G "$EXISTING/test/model_epoch*/test_results.p" >/dev/null; then
  echo "  already complete: $EXISTING -- skipping"
  exit 0
fi

# --- finetune ---------------------------------------------------------------
nh-run finetune --config-file "$CFG"

RUN_DIR=$(ls -dt runs/${NAME}_* 2>/dev/null | head -1)
if [[ -z "${RUN_DIR:-}" ]]; then
  echo "finetune produced no runs/${NAME}_* dir" >&2
  exit 3
fi
echo "  run dir: $RUN_DIR"

LAST=$(ls "$RUN_DIR"/model_epoch*.pt 2>/dev/null | sort | tail -1 || true)
if [[ -z "${LAST:-}" ]]; then
  echo "no checkpoint written in $RUN_DIR" >&2
  exit 4
fi
EPOCH=$(basename "$LAST" .pt | sed 's/model_epoch//')
echo "  evaluating epoch $EPOCH"

# --- evaluate ---------------------------------------------------------------
nh-run evaluate --run-dir "$RUN_DIR" --epoch "$((10#$EPOCH))" --period test

if compgen -G "$RUN_DIR/test/model_epoch*/test_results.p" >/dev/null; then
  echo "[$(date -Is)] OK  $RUN_DIR"
else
  echo "evaluate wrote no test_results.p in $RUN_DIR" >&2
  exit 5
fi
