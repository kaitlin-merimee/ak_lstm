#!/bin/bash
#SBATCH --job-name=t0_score
#SBATCH --account=civil-np
#SBATCH --partition=civil-np
#SBATCH --qos=civil-np
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x_%j.out
# Converts the nine T0 pickles to the common schema (results/common) and scores them
# with eval_protocol.py. Baseline = first line of the list (the h1024 backbone).
set -euo pipefail
module purge
module load miniconda3/25.9.1
eval "$(conda shell.bash hook)"
conda activate neuralhydrology
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm

LIST=${LIST:-configs/c3_t0_runs.txt}
RUNS=()
while IFS= read -r PAT; do
  PAT=${PAT%$'\r'}
  [ -n "$PAT" ] || continue
  python src/nh_to_common.py --glob "$PAT" --expect-epoch 20 --out results/common
  RUNS+=("$(basename "$(ls -d runs/${PAT})")")
done < "$LIST"
echo "runs: ${RUNS[*]}"

python src/eval_protocol.py --data results/common \
  --assign data/protocol/basin_assignments_v3b.csv \
  --runs "${RUNS[@]}" --baseline "${RUNS[0]}" \
  --out results/eval_t0 --n-boot 500 --plots

cat results/eval_t0/checks.txt
grep -v ',ok,' results/common/run_registry.csv || true
