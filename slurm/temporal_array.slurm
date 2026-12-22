#!/bin/bash
#SBATCH --job-name=ak_temporal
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
# §9c temporal-split CEILING runs. Train 1981-2010 on donors + all 91 maritime
# AK gauges; test 2010-2015 at those same gauges.
#
# THIS IS NOT PUB. The model has seen every target basin's own history. It exists
# to bound what is achievable with these forcings, so the spatial numbers can be
# read as a fraction of an attainable ceiling instead of an unanchored 0.25.
# Report alongside the spatial results, always labelled as an upper bound.
#
# Why this is a separate script from joint_array.slurm: that script's pre-flight
# aborts when test_basin_file has >40 basins, which is the right check for a fold
# and the wrong one here. These runs deliberately test on the full AK set and
# deliberately overlap train and test. The guard below asserts that the overlap
# is COMPLETE and intentional rather than partial and accidental, and pins
# test_start_date, which is the field that leaked 1981 into all 44 sweep runs.
#
# Submit FROM A GRANITE LOGIN NODE:
#
#   mkdir -p slurm/logs
#   python src/make_temporal_configs.py
#   sbatch --array=1-2 slurm/temporal_array.slurm
#
# Evaluation runs separately:
#   python src/eval_alaska.py --glob 'temporal_*'

set -euo pipefail
module purge
module load miniconda3/25.9.1
module load cuda/12.1
source activate neuralhydrology

export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

REPO=/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
cd "$REPO"

MANIFEST="${MANIFEST:-configs/temporal_array_manifest.txt}"
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")
read -r CONFIG WD EXTRA <<< "$LINE"
[[ -n "${CONFIG:-}" ]] || { echo "no manifest line ${SLURM_ARRAY_TASK_ID} in ${MANIFEST}"; exit 2; }
[[ -f "$CONFIG" ]] || { echo "config not found: $CONFIG"; exit 2; }

STEM=$(basename "$CONFIG" .yml)
echo "task=${SLURM_ARRAY_TASK_ID} config=${CONFIG} wd=${WD} stem=${STEM} node=$(hostname) extra=${EXTRA:-}"

EXISTING=$(find runs -maxdepth 1 -type d -name "${STEM}_[0-9][0-9][0-9][0-9]_[0-9]*" 2>/dev/null | sort | tail -1 || true)
if [[ -n "$EXISTING" ]] && [[ -f "${EXISTING}/model_epoch020.pt" ]]; then
    echo "SKIP: ${EXISTING} already trained to epoch 20"
    exit 0
fi

python -c "import numpy, scipy.stats, torch; print('imports ok, cuda:', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

# --- pre-flight: the overlap must be TOTAL and the test window must be 2010 --
python - "$CONFIG" <<'PY'
import sys, yaml, pathlib
c = yaml.safe_load(open(sys.argv[1]))
for key in ("train_basin_file", "test_basin_file"):
    if not c.get(key):
        sys.exit(f"FATAL: no {key} in config")

def ids(p):
    return {l.strip() for l in pathlib.Path(str(p).strip()).read_text().splitlines() if l.strip()}

tr, te = ids(c["train_basin_file"]), ids(c["test_basin_file"])
print(f"train={len(tr)} test={len(te)} overlap={len(tr & te)}")
print(f"train window {c.get('train_start_date')} - {c.get('train_end_date')}")
print(f"test  window {c.get('test_start_date')} - {c.get('test_end_date')}")

missing = te - tr
if missing:
    sys.exit(f"FATAL: {len(missing)} test basins absent from train, e.g. "
             f"{sorted(missing)[:5]} - a temporal ceiling run must train on ALL "
             "of them. Partial overlap means the lists were built wrong.")

if str(c.get("test_start_date")).strip() != "01/10/2010":
    sys.exit(f"FATAL: test_start_date={c.get('test_start_date')} - must be "
             "01/10/2010. AK gauges are in training here, so an earlier test "
             "start scores the model on its own training years.")

if str(c.get("train_end_date")).strip() != "30/09/2010":
    sys.exit(f"FATAL: train_end_date={c.get('train_end_date')} - expected 30/09/2010")

print("pre-flight ok: full intentional overlap, test window starts after train end")
PY

echo "--- train start $(date -Is)"
python src/train_custom.py "$CONFIG" --weight-decay "$WD" --gpu 0 ${EXTRA:-}
echo "--- train done $(date -Is)"

RUN=$(find runs -maxdepth 1 -type d -name "${STEM}_[0-9][0-9][0-9][0-9]_[0-9]*" -newermt '-3 days' | sort | tail -1)
if [[ -n "$RUN" ]] && [[ -f "${RUN}/model_epoch020.pt" ]]; then
    echo "--- pruning optimizer states in $RUN"
    find "$RUN" -maxdepth 1 -name 'optimizer_state_epoch*.pt' -delete
    du -sh "$RUN"
fi
