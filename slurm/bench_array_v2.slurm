#!/bin/bash
#SBATCH --job-name=ak_bench
#SBATCH --account=rai
#SBATCH --partition=rai-gpu-grn
#SBATCH --qos=rai-gpu-grn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=196G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=48:00:00
#SBATCH --output=slurm/logs/%x_%A_%a.out
#
# Phase-1 benchmark array. Submit AFTER nb08_prep_runs.py:
#   mkdir -p slurm/logs
#   sbatch --array=1-7%3 slurm/bench_array.slurm
# (%3 throttle = at most 3 concurrent H200 jobs; adjust to queue reality.)
#
# Each line of configs/phase1_manifest.txt is "<config_path> <weight_decay>".
# If a job hits the 48h wall, resume from the last checkpoint:
#   nh-run continue-training --run-dir runs/<experiment>_<timestamp>

set -euo pipefail
module purge
module load miniconda3/25.9.1
module load cuda/12.1
source activate neuralhydrology

# granite node images ship an older system libstdc++ than the env's numpy/scipy
# were built against (GLIBCXX_3.4.29 ImportError) — prefer the conda env's runtime.
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

REPO=/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
cd "$REPO"

# resume a run from its last checkpoint instead of starting a new one
if [ -n "${RESUME_DIR:-}" ]; then
  echo "resuming $RESUME_DIR"
  nh-run continue_training --run-dir "$RESUME_DIR" --gpu 0
  exit $?
fi
MANIFEST="${MANIFEST:?set MANIFEST=configs/<name>.txt before submitting}"
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")
read -r CONFIG WD EXTRA <<< "$LINE"

echo "task=${SLURM_ARRAY_TASK_ID} config=${CONFIG} weight_decay=${WD} node=$(hostname) extra=${EXTRA}"
python -c "import numpy, scipy.stats, torch; print('imports ok, cuda:', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

python src/train_custom.py "$CONFIG" --weight-decay "$WD" --gpu 0 ${EXTRA}
