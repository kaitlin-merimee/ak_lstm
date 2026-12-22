#!/bin/bash
#SBATCH --job-name=make_tt
#SBATCH --account=civil-np
#SBATCH --partition=civil-np
#SBATCH --qos=civil-np
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x_%j.out
# Builds streamflow_log / streamflow_sqrt pickles for the logq/sqrtq ablations,
# then patches both configs to train on them. Nothing is submitted to granite.
set -euo pipefail
module purge
module load miniconda3/25.9.1
eval "$(conda shell.bash hook)"
conda activate neuralhydrology
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm

LOGQ=$(ls configs/c3/*/abl_c3_logq.yml)
SQRTQ=$(ls configs/c3/*/abl_c3_sqrtq.yml)
echo "logq=$LOGQ sqrtq=$SQRTQ"

python src/make_transformed_target.py --config "$LOGQ" \
  --extra-lists data/basin_lists/v3b/maritime_eval_v3b.txt --eps 0.01

python src/patch_transform_configs.py --meta data/transformed_targets/transformed_targets_c3.json \
  --logq "$LOGQ" --sqrtq "$SQRTQ"

diff "$LOGQ.bak" "$LOGQ" || true
diff "$SQRTQ.bak" "$SQRTQ" || true
