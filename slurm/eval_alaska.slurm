#!/bin/bash
#SBATCH --job-name=ak_eval
#SBATCH --account=civil-np
#SBATCH --partition=civil-np
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/ak_eval_%j.out

# Batch zero-shot Alaska evaluation (CPU). Survives SSH disconnects.
# Usage:
#   sbatch slurm/eval_alaska.slurm                    # all bench_* runs
#   sbatch slurm/eval_alaska.slurm 'strat_*'          # donor strategies later
#   sbatch --export=ALL,FORCE=1 slurm/eval_alaska.slurm   # re-score finished runs

set -euo pipefail
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm

module purge
module load miniconda3/25.9.1
conda activate neuralhydrology

# same libstdc++ fix as granite; harmless if unneeded on notchpeak
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

RUN_GLOB="${1:-bench_*}"
shift || true
EXTRA=("$@")
if [[ ${#EXTRA[@]} -eq 0 && "${FORCE:-0}" == "1" ]]; then EXTRA=(--force); fi

echo "glob=${RUN_GLOB} extra=${EXTRA[*]:-}"
python -c "import neuralhydrology, torch; print('nh + torch import OK')"

python src/eval_alaska.py --glob "${RUN_GLOB}" "${EXTRA[@]+"${EXTRA[@]}"}"
