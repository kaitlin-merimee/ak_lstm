#!/bin/bash
#SBATCH --job-name=ft_array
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
MANIFEST=${MANIFEST:-configs/ft_array_manifest.txt}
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
NAME=$(python -c "import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))['experiment_name'])" "$CFG")
echo "[$(date -Is)] task ${SLURM_ARRAY_TASK_ID}  ${NAME}"
echo "  config: $CFG"

# --- idempotence: skip a fold that already finished -------------------------
for d in runs/${NAME}_*; do
  if [[ -d "$d" ]] && compgen -G "$d/test/model_epoch*/test_results.p" >/dev/null; then
    echo "  already complete: $d -- skipping"
    exit 0
  fi
done

# --- finetune ---------------------------------------------------------------
nh-run finetune --config-file "$CFG"

LOGF="logs/ft_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
RUN_DIR=$(grep -h "Folder structure created at" "$LOGF" 2>/dev/null | tail -n 1 | sed 's/.*created at //')
[[ -z "${RUN_DIR:-}" ]] && RUN_DIR=$(ls -dt runs/${NAME}_* 2>/dev/null | head -1)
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

# --- verify evaluate actually produced results ------------------------------
if compgen -G "$RUN_DIR/test/model_epoch*/test_results.p" >/dev/null; then
  echo "[$(date -Is)] OK  $RUN_DIR"
else
  echo "evaluate wrote no test_results.p in $RUN_DIR" >&2
  exit 5
fi

# --- prune intermediate checkpoints, keep only the final epoch --------------
# 1,274 folds x 8 ckpts x 17 MB = ~173 GB unpruned, on a volume with 224 GB free.
# Pruned: ~22 GB. Safe here because evaluate is verified above.
# The case guard is load-bearing (convention 19): an unset RUN_DIR expands
# runs/${EXP}_* to runs/_* and matches the _archive_* dirs.
case "${RUN_DIR:-}" in
  runs/_*|"") echo "refusing to prune: bad RUN_DIR '${RUN_DIR:-<unset>}'" >&2; exit 1 ;;
esac
[[ -d "$RUN_DIR" ]] || { echo "refusing to prune: no such dir $RUN_DIR" >&2; exit 1; }

find "$RUN_DIR" -maxdepth 1 -name 'model_epoch00[1-7].pt' -delete
echo "pruned intermediate checkpoints in $RUN_DIR"
