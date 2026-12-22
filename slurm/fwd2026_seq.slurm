#!/bin/bash
#SBATCH --job-name=fwd2026
#SBATCH --account=notchpeak-shared-short
#SBATCH --partition=notchpeak-shared-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/%x_%j.out
# One job, all forward runs in sequence (the shared-short QOS rejects an 8-task array).
# A failed run is reported and the loop moves on. Finished dirs are skipped, so resubmitting is safe.
set -uo pipefail
module purge
module load miniconda3/25.9.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate neuralhydrology

cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
ok=0; bad=0
while IFS= read -r RUN_DIR; do
    [ -z "${RUN_DIR}" ] && continue
    echo "=== ${RUN_DIR}  $(date +%T)"
    if compgen -G "${RUN_DIR}/test/model_epoch*/test_results.p" > /dev/null; then
        echo "    already evaluated, skipping"; ok=$((ok+1)); continue
    fi
    if nh-run evaluate --run-dir "${RUN_DIR}" --gpu -1; then
        ok=$((ok+1))
    else
        echo "    FAILED: ${RUN_DIR}"; bad=$((bad+1))
    fi
done < configs/fwd2026_manifest.txt
echo "done: ${ok} ok, ${bad} failed"
ls -l runs/fwd2026_*/test/model_epoch*/test_results.p
