#!/bin/bash
#SBATCH --job-name=ak_bench_nse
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
# Act 1 rerun: architecture sweep at FIXED NSE loss, plus seed replicates.
# The original nine benchmarks confounded architecture with loss (8 of 9 were
# MSE) and with the LR schedule, so no architecture claim was supported.
#
# Resources match joint_array.slurm: same donor pool scale (13,189 basins),
# same 20 epochs, and 196G is known to schedule on rai-gpu-grn.
#
# Submit FROM A GRANITE LOGIN NODE:
#
#   mkdir -p slurm/logs
#   python src/make_act1_nse_configs.py
#   sbatch --array=1-9%2 slurm/bench_array.slurm
#
# Manifest line is "<config_path> <weight_decay>" — same contract as
# joint_array.slurm, so train_custom.py needs no changes.
#
# Evaluation is NOT done here, matching the bench workflow:
#   python src/eval_alaska.py --glob 'bench_nse_*'
#
# Resume a walltime-killed job with:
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

MANIFEST="${MANIFEST:-configs/act1_nse_manifest.txt}"
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")
read -r CONFIG WD EXTRA <<< "$LINE"
[[ -n "${CONFIG:-}" ]] || { echo "no manifest line ${SLURM_ARRAY_TASK_ID} in ${MANIFEST}"; exit 2; }
[[ -f "$CONFIG" ]] || { echo "config not found: $CONFIG"; exit 2; }

STEM=$(basename "$CONFIG" .yml)
echo "task=${SLURM_ARRAY_TASK_ID} config=${CONFIG} wd=${WD} stem=${STEM} node=$(hostname) extra=${EXTRA:-}"

# --- idempotency: skip a run that already trained to completion -------------
EXISTING=$(find runs -maxdepth 1 -type d -name "${STEM}_[0-9][0-9][0-9][0-9]_[0-9]*" 2>/dev/null | sort | tail -1 || true)
if [[ -n "$EXISTING" ]] && [[ -f "${EXISTING}/model_epoch020.pt" ]]; then
    echo "SKIP: ${EXISTING} already trained to epoch 20"
    exit 0
fi

python -c "import numpy, scipy.stats, torch; print('imports ok, cuda:', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

# --- pre-flight: train and test sets must be DISJOINT -----------------------
# joint_array.slurm's ">40 test basins" guard is a fold check and does not apply
# here (the AK eval set is legitimately ~93). The real invariant for a zero-shot
# benchmark is that no test basin appears in training. Also asserts the loss is
# NSE, since the entire point of this array is holding loss fixed.
python - "$CONFIG" <<'PY'
import sys, yaml, pathlib
c = yaml.safe_load(open(sys.argv[1]))
for key in ("train_basin_file", "test_basin_file"):
    if not c.get(key):
        sys.exit(f"FATAL: no {key} in config")

def ids(p):
    return {l.strip() for l in pathlib.Path(str(p).strip()).read_text().splitlines() if l.strip()}

tr, te = ids(c["train_basin_file"]), ids(c["test_basin_file"])
print(f"train={len(tr)} test={len(te)} loss={c.get('loss')} "
      f"model={c.get('model')} hidden={c.get('hidden_size')} seed={c.get('seed')}")
if c.get("loss") != "NSE":
    sys.exit(f"FATAL: loss={c.get('loss')} - this array is the fixed-NSE sweep")
both = tr & te
if both:
    sys.exit(f"FATAL: {len(both)} basins in BOTH train and test, e.g. {sorted(both)[:5]}")
print("pre-flight ok: train/test disjoint")
PY

echo "--- train start $(date -Is)"
python src/train_custom.py "$CONFIG" --weight-decay "$WD" --gpu 0 ${EXTRA:-}
echo "--- train done $(date -Is)"

# --- prune optimizer states (35 MB x 20 epochs = 700 MB per run) ------------
RUN=$(find runs -maxdepth 1 -type d -name "${STEM}_[0-9][0-9][0-9][0-9]_[0-9]*" -newermt '-3 days' | sort | tail -1)
if [[ -n "$RUN" ]] && [[ -f "${RUN}/model_epoch020.pt" ]]; then
    echo "--- pruning optimizer states in $RUN"
    find "$RUN" -maxdepth 1 -name 'optimizer_state_epoch*.pt' -delete
    du -sh "$RUN"
fi
