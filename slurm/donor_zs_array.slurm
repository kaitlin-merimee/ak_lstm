#!/bin/bash
#SBATCH -A civil-np
#SBATCH -p civil-np
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 5:00:00
#SBATCH -J donor_zs
#SBATCH -o /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm/logs/donor_zs_%A_%a.out
# Zero-shot score one finished donor v4 run per task on all maritime gauges (CPU, ~68 s/basin).
# Submit with slurm/submit_donor_zs.sh (it builds LIST and the array range).
set -euo pipefail
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
PY=$HOME/.conda/envs/neuralhydrology/bin/python
: "${LIST:?LIST not set}"
RUN=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST")
[ -n "$RUN" ] || { echo "no line ${SLURM_ARRAY_TASK_ID} in $LIST"; exit 2; }
[ -f "runs/$RUN/model_epoch020.pt" ] || { echo "not finished: $RUN"; exit 3; }
mkdir -p results/donor_v4_zs
echo "$(date) start $RUN"
$PY src/eval_alaska.py --glob "$RUN" --ranking "results/donor_v4_zs/${RUN}.csv"
echo "$(date) done $RUN"
