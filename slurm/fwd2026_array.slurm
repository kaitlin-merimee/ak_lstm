#!/bin/bash
#SBATCH --job-name=fwd2026
#SBATCH --account=notchpeak-shared-short
#SBATCH --partition=notchpeak-shared-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/logs/%x_%A_%a.out
# If the header that ran fwd2026_lb730 (job 15632991) differs, use that one.
set -euo pipefail
module purge
module load miniconda3/25.9.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate neuralhydrology

cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
RUN_DIR=$(sed -n "${SLURM_ARRAY_TASK_ID}p" configs/fwd2026_manifest.txt)
echo "task ${SLURM_ARRAY_TASK_ID} -> ${RUN_DIR}"
if compgen -G "${RUN_DIR}/test/model_epoch*/test_results.p" > /dev/null; then
    echo "already evaluated, skipping"; exit 0
fi
nh-run evaluate --run-dir "${RUN_DIR}" --gpu -1
ls -l "${RUN_DIR}"/test/model_epoch*/test_results.p
