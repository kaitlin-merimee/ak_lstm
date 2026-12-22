#!/bin/bash
#SBATCH --job-name=t0_eval
#SBATCH --account=civil-np
#SBATCH --partition=civil-np
#SBATCH --qos=civil-np
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=1-9%3
#SBATCH --output=slurm/logs/%x_%A_%a.out
# T0 (zero-shot) evaluation of the nine finished c3 backbones.
# One task per line of configs/c3_t0_runs.txt. Writes test/model_epoch020/test_results.p
# via eval_alaska.py (CPU, WY2011-2024 window, v3b list). Fails loudly if a pattern
# matches 0 or >1 run dirs, or if the run is not at epoch 20.
set -euo pipefail
module purge
module load miniconda3/25.9.1
eval "$(conda shell.bash hook)"
conda activate neuralhydrology
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm

LIST=${LIST:-configs/c3_t0_runs.txt}
PAT=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST" | tr -d '\r')
echo "task=${SLURM_ARRAY_TASK_ID} pattern=${PAT} host=$(hostname)"

mapfile -t M < <(ls -d runs/${PAT} 2>/dev/null || true)
if [ "${#M[@]}" -ne 1 ]; then echo "ERROR: pattern matched ${#M[@]} dirs: ${M[*]:-none}"; exit 2; fi
RUN="${M[0]#runs/}"
[ -f "runs/${RUN}/model_epoch020.pt" ] || { echo "ERROR: ${RUN} has no model_epoch020.pt"; exit 3; }

python src/eval_alaska.py --glob "${RUN}" --force-eval

P="runs/${RUN}/test/model_epoch020/test_results.p"
[ -f "$P" ] || { echo "ERROR: eval finished but ${P} missing"; exit 4; }
python -c "import pickle,sys; d=pickle.load(open(sys.argv[1],'rb')); print('basins in pickle:', len(d))" "$P"
echo "done ${RUN}"
