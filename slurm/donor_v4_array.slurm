#!/bin/bash
#SBATCH --job-name=donor_v4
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
# v4 donor study. Same resources and launch line as bench_array.slurm (which trained the c3
# backbones), with three changes: MANIFEST is required (no default), the run id comes from the
# config's experiment_name (strat configs share basenames across seed/input folders), and the
# epoch count for skip/prune is read from the config (so the 1-epoch smoke run works too).
#
#   sbatch -M granite --export=ALL,MANIFEST=configs/donor_v4/smoke/smoke_manifest.txt --array=1 slurm/donor_v4_array.slurm
#   sbatch -M granite --dependency=afterok:<SMOKE_JOBID> --export=ALL,MANIFEST=configs/donor_v4/train_manifest.txt \
#          --array=1-186%8 slurm/donor_v4_array.slurm
# Resume a walltime-killed run: nh-run continue-training --run-dir runs/<experiment>_<timestamp>

set -euo pipefail
module purge
module load miniconda3/25.9.1
module load cuda/12.1
source activate neuralhydrology
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

REPO=/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
cd "$REPO"

[[ -n "${MANIFEST:-}" ]] || { echo "FATAL: pass MANIFEST via --export"; exit 2; }
[[ -f "$MANIFEST" ]] || { echo "FATAL: manifest not found: $MANIFEST (run src/build_donor_manifest.py first)"; exit 2; }
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")
read -r CONFIG WD EXTRA <<< "$LINE"
[[ -n "${CONFIG:-}" ]] || { echo "no manifest line ${SLURM_ARRAY_TASK_ID} in ${MANIFEST}"; exit 2; }
[[ -f "$CONFIG" ]] || { echo "config not found: $CONFIG"; exit 2; }

read -r EXP EPOCHS <<< "$(python -c "import yaml,sys; c=yaml.safe_load(open('$CONFIG')); print(c['experiment_name'], c['epochs'])")"
LAST=$(printf "model_epoch%03d.pt" "$EPOCHS")
echo "task=${SLURM_ARRAY_TASK_ID} config=${CONFIG} exp=${EXP} epochs=${EPOCHS} wd=${WD} node=$(hostname)"

# --- idempotency: skip a run that already trained to completion
EXISTING=$(find runs -maxdepth 1 -type d -name "${EXP}_[0-9][0-9][0-9][0-9]_[0-9]*" 2>/dev/null | sort | tail -1 || true)
if [[ -n "$EXISTING" ]] && [[ -f "${EXISTING}/${LAST}" ]]; then
    echo "SKIP: ${EXISTING} already has ${LAST}"; exit 0
fi

python -c "import numpy, scipy.stats, torch; print('imports ok, cuda:', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

# --- pre-flight: disjoint train/test, NSE loss, every train basin readable (data + statics)
python - "$CONFIG" <<'PY'
import sys, yaml, pathlib, glob
import pandas as pd
c = yaml.safe_load(open(sys.argv[1]))
ids = lambda p: {l.strip() for l in pathlib.Path(str(p).strip()).read_text().splitlines() if l.strip()}
tr, te = ids(c["train_basin_file"]), ids(c["test_basin_file"])
print(f"train={len(tr)} test={len(te)} loss={c.get('loss')} model={c.get('model')} seed={c.get('seed')} "
      f"inputs={len(c['dynamic_inputs'])} embed={'statics_embedding' in c}")
if c.get("loss") != "NSE": sys.exit(f"FATAL: loss={c.get('loss')}")
if tr & te: sys.exit(f"FATAL: {len(tr & te)} basins in both train and test")
D = pathlib.Path(str(c["data_dir"]).strip())
subs = {b.split("_")[0] for b in tr}
miss_ts = [b for b in tr if not (D / "timeseries" / "csv" / b.split("_")[0] / f"{b}.csv").exists()]
if miss_ts: sys.exit(f"FATAL: {len(miss_ts)} train basins without a time-series csv, e.g. {miss_ts[:5]}")
have = set()
for s in subs:
    for f in glob.glob(str(D / "attributes" / s / "attributes_hydroatlas_*.csv")):
        have |= set(pd.read_csv(f, usecols=[0]).iloc[:, 0].astype(str))
miss_at = tr - have
if miss_at: sys.exit(f"FATAL: {len(miss_at)} train basins without HydroATLAS attributes, e.g. {sorted(miss_at)[:5]}")
print("pre-flight ok: disjoint, NSE, all train basins have csv + statics")
PY

echo "--- train start $(date -Is)"
python src/train_custom.py "$CONFIG" --weight-decay "$WD" --gpu 0 ${EXTRA:-}
echo "--- train done $(date -Is)"

RUN=$(find runs -maxdepth 1 -type d -name "${EXP}_[0-9][0-9][0-9][0-9]_[0-9]*" -newermt '-3 days' | sort | tail -1)
if [[ -n "$RUN" ]] && [[ -f "${RUN}/${LAST}" ]]; then
    echo "OK ${RUN} reached ${LAST}"
    find "$RUN" -maxdepth 1 -name 'optimizer_state_epoch*.pt' -delete
    du -sh "$RUN"
else
    echo "FATAL: no ${LAST} found for ${EXP}"; exit 3
fi
