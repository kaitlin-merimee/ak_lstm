#!/bin/bash
#SBATCH --job-name=ak_eval
#SBATCH --account=civil-np
#SBATCH --partition=civil-np
#SBATCH --qos=civil-np
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=slurm/logs/%x_%A_%a.out
#
# Alaska evaluation, one run dir per array task.
# eval_alaska.py runs NH with gpu=-1 / device=cpu, so this is a CPU job — no
# granite allocation needed and it can be submitted from notchpeak.
#
#   sbatch --array=1-$(wc -l < configs/eval_manifest.txt)%12 slurm/eval_array.slurm
#
# Each task writes its own ranking fragment; runs/alaska_eval_ranking.csv is
# rebuilt afterwards by src/rebuild_ranking.py. Tasks never touch a shared file.

set -uo pipefail

REPO=/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
MANIFEST="${MANIFEST:-${REPO}/configs/eval_manifest.txt}"
PARTS="${REPO}/runs/_ranking_parts"

cd "$REPO" || exit 1
mkdir -p "$PARTS" slurm/logs

module load miniconda3/25.9.1
source activate neuralhydrology
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

RUN=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")
if [ -z "${RUN:-}" ]; then
  echo "no manifest line ${SLURM_ARRAY_TASK_ID} in $MANIFEST"; exit 1
fi

echo "=== task ${SLURM_ARRAY_TASK_ID}: ${RUN}"
echo "=== host $(hostname)  start $(date -Is)"

# --- pre-flight: refuse to evaluate an under-trained checkpoint -------------
# A walltime-killed run has fewer checkpoints than its config's `epochs`.
# Scoring one silently puts a short-trained model in the ranking.
EPOCHS=$(python - "$RUN" <<'PY'
import sys, yaml, pathlib
cfg = yaml.safe_load((pathlib.Path('runs') / sys.argv[1] / 'config.yml').read_text())
print(int(cfg.get('epochs', 0)))
PY
)
LAST=$(ls runs/"$RUN"/model_epoch*.pt 2>/dev/null | sed 's/.*model_epoch0*//; s/\.pt//' | sort -n | tail -1)
echo "=== config epochs=${EPOCHS}  last checkpoint=${LAST:-none}"
if [ -z "${LAST:-}" ] || [ "$LAST" -lt "$EPOCHS" ]; then
  echo "PRE-FLIGHT FAIL: ${RUN} has epoch ${LAST:-none} of ${EPOCHS} — not evaluating"
  exit 2
fi

python src/eval_alaska.py \
  --glob "$RUN" \
  --ranking "${PARTS}/${RUN}.csv" \
  ${EVAL_ARGS:-}

status=$?
echo "=== done $(date -Is) exit ${status}"
exit $status
