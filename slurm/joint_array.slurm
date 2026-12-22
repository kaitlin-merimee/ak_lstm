#!/bin/bash
#SBATCH --job-name=ak_joint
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
# Joint training: ONE model per fold on (global donors + AK minus held-out fold),
# tested on the held-out fold. The alternative to sequential fine-tuning.
# Also drives the Alaska-only control via a different manifest.
#
# Submit FROM A GRANITE LOGIN NODE (sbatch fails from notchpeak for granite
# partitions), after generating all configs up front:
#
#   mkdir -p slurm/logs
#   sbatch --array=1-5%3 slurm/joint_array.slurm
#   MANIFEST=configs/akonly_array_manifest.txt \
#     sbatch --array=1-5%3 --time=8:00:00 --job-name=ak_only slurm/joint_array.slurm
#
# Each manifest line is "<config_path> <weight_decay>" — same contract as
# configs/phase1_manifest.txt, so train_custom.py needs no changes.
#
# If a job hits the wall, resume:
#   nh-run continue-training --run-dir runs/<experiment>_<timestamp>
#
# Evaluation is NOT done here — it runs separately, matching the bench workflow:
#   python src/eval_alaska.py --glob 'joint_*'
# Keeping train and eval apart means an eval bug doesn't cost a 24-hour run.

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

MANIFEST="${MANIFEST:-configs/joint_array_manifest.txt}"
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")
read -r CONFIG WD EXTRA <<< "$LINE"
[[ -n "${CONFIG:-}" ]] || { echo "no manifest line ${SLURM_ARRAY_TASK_ID} in ${MANIFEST}"; exit 2; }
[[ -f "$CONFIG" ]] || { echo "config not found: $CONFIG"; exit 2; }

STEM=$(basename "$CONFIG" .yml)
echo "task=${SLURM_ARRAY_TASK_ID} config=${CONFIG} wd=${WD} stem=${STEM} node=$(hostname) extra=${EXTRA:-}"

# --- idempotency: skip a fold that already trained to completion -------------
# Guards against the array double-submission that has bitten three times.
EXISTING=$(find runs -maxdepth 1 -type d -name "${STEM}_[0-9][0-9][0-9][0-9]_[0-9]*" 2>/dev/null | sort | tail -1 || true)
if [[ -n "$EXISTING" ]] && [[ -f "${EXISTING}/model_epoch020.pt" ]]; then
    echo "SKIP: ${EXISTING} already trained to epoch 20"
    exit 0
fi

python -c "import numpy, scipy.stats, torch; print('imports ok, cuda:', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

# --- confirm the fold's test list is fold-specific, not the full AK set ------
# gen_strat_configs.py has no --test-list, so test_basin_file must be patched in
# afterwards. If that patch was missed, the model evaluates on basins it trained
# on. Fail loudly here rather than produce a silently leaked result.
python - "$CONFIG" "${STEM:-}" <<'PY'
import sys, yaml, pathlib
c = yaml.safe_load(open(sys.argv[1]))
stem = sys.argv[2] if len(sys.argv) > 2 else ""
tb = c.get("test_basin_file")
if not tb:
    sys.exit("FATAL: no test_basin_file in config")
n = sum(1 for l in pathlib.Path(str(tb).strip()).read_text().splitlines() if l.strip())
print(f"test_basin_file={tb} ({n} basins)")
# Zero-shot donor-strategy runs are evaluated on all 93 AK gauges by design;
# only fold-based runs (joint_*, akonly_*) need a fold-specific test list.
# Key on experiment_name, not the config filename: the akonly configs are
# themselves named strat_sp5f0*.yml.
name = str(c.get("experiment_name", stem))
if (name.startswith("joint_") or name.startswith("akonly_")) and n > 40:
    sys.exit(f"FATAL: {n} test basins - looks like the full AK set, not a fold. "
             "Patch test_basin_file per fold before submitting.")
PY

echo "--- train start $(date -Is)"
python src/train_custom.py "$CONFIG" --weight-decay "$WD" --gpu 0 ${EXTRA:-}
echo "--- train done $(date -Is)"

# --- prune optimizer states (35 MB x 20 epochs = 700 MB per run) -------------
# Only needed to resume a killed job; useless once training completed.
RUN=$(find runs -maxdepth 1 -type d -name "${STEM}_[0-9][0-9][0-9][0-9]_[0-9]*" -newermt '-3 days' | sort | tail -1)
if [[ -n "$RUN" ]] && [[ -f "${RUN}/model_epoch020.pt" ]]; then
    echo "--- pruning optimizer states in $RUN"
    find "$RUN" -maxdepth 1 -name 'optimizer_state_epoch*.pt' -delete
    du -sh "$RUN"
fi
