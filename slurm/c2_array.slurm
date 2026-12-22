#!/bin/bash
#SBATCH --job-name=ak_bench
#SBATCH --account=rai
#SBATCH --partition=rai-gpu-grn
#SBATCH --qos=rai-gpu-grn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=196G
#SBATCH --gres=gpu:1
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
eval "$(conda shell.bash hook)"
conda activate neuralhydrology

# granite node images ship an older system libstdc++ than the env's numpy/scipy
# were built against (GLIBCXX_3.4.29 ImportError) — prefer the conda env's runtime.
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

REPO=/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
cd "$REPO"

MANIFEST="${MANIFEST:-configs/c2_bench_manifest.txt}"
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")
read -r CONFIG WD EXTRA <<< "$LINE"
echo "task=${SLURM_ARRAY_TASK_ID} config=${CONFIG} wd=${WD} node=$(hostname)"

[ -n "${CONFIG:-}" ] && [ -f "$CONFIG" ] || { echo "FATAL: bad CONFIG '${CONFIG:-}'"; exit 1; }
python src/train_custom.py "$CONFIG" --weight-decay "$WD" ${EXTRA:-}

EXP=$(grep -E '^experiment_name:' "$CONFIG" | awk '{print $2}' | tr -d '"'"'"'')
[ -n "$EXP" ] || { echo "FATAL: no experiment_name in $CONFIG"; exit 1; }
RUN_DIR=$(ls -dt runs/"$EXP"_[0-3]* 2>/dev/null | head -1)
case "$RUN_DIR" in ''|runs/_*) echo "FATAL: bad RUN_DIR '$RUN_DIR'"; exit 1;; esac

echo "evaluating $RUN_DIR"
nh-run evaluate --run-dir "$RUN_DIR" --epoch 20
find "$RUN_DIR" -name 'model_epoch0*.pt' ! -name 'model_epoch020.pt' -delete
