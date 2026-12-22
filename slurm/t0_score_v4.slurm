#!/bin/bash
#SBATCH --job-name=t0_score_v4
#SBATCH --account=civil-np
#SBATCH --partition=civil-np
#SBATCH --qos=civil-np
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x_%j.out
# Scores the 14 c3 zero-shot (T0) runs on evaluation set v4.
# v4 version of t0_score.slurm (Sep 30). Differences:
#   - reads configs/c3_t0_runs_v4.txt (12 untransformed) then
#     configs/c3_t0_runs_v4_tt.txt (logq, sqrtq with --transform)
#   - writes to NEW dirs results/common_v4 and results/eval_t0_v4, so the
#     observations file is rebuilt from the corrected v4 pickles and nothing
#     from the superseded Sep 30 scoring is mixed in
#   - assignments = data/protocol/basin_assignments_v4.csv
#   - the EA-LSTM resume is scored through the bench_c3_ealstm_lb730_resumed
#     symlink, so its run name isn't "continue_training_from_epoch006"
#   - every pattern must match exactly one run dir with an epoch-20 test pickle
set -euo pipefail
module purge
module load miniconda3/25.9.1
eval "$(conda shell.bash hook)"
conda activate neuralhydrology
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm

LIST=${LIST:-configs/c3_t0_runs_v4.txt}
LIST_TT=${LIST_TT:-configs/c3_t0_runs_v4_tt.txt}
META=${META:-data/transformed_targets/transformed_targets_c3.json}
COMMON=results/common_v4
OUT=results/eval_t0_v4
ASSIGN=data/protocol/basin_assignments_v4.csv

for f in "$LIST" "$LIST_TT" "$META" "$ASSIGN"; do
  [ -f "$f" ] || { echo "ERROR: missing $f"; exit 2; }
done
if [ -e "$COMMON" ] || [ -e "$OUT" ]; then
  echo "ERROR: $COMMON or $OUT already exists; move it aside first"; exit 2
fi

resolve() {  # pattern -> run name under runs/ (exactly one match, epoch-20 pickle)
  local pat="$1"
  case "$pat" in
    *bench_c3_ealstm_lb730*) pat="bench_c3_ealstm_lb730_resumed" ;;
  esac
  mapfile -t M < <(ls -d runs/${pat} 2>/dev/null || true)
  if [ "${#M[@]}" -ne 1 ]; then
    echo "ERROR: pattern '${pat}' matched ${#M[@]} dirs: ${M[*]:-none}" >&2; return 1
  fi
  local run="${M[0]#runs/}"
  [ -f "runs/${run}/test/model_epoch020/test_results.p" ] || {
    echo "ERROR: runs/${run}/test/model_epoch020/test_results.p missing" >&2; return 1; }
  echo "$run"
}

RUNS=()
echo "== untransformed runs ($LIST)"
while IFS= read -r PAT; do
  PAT=${PAT%$'\r'}
  [ -n "$PAT" ] || continue
  RUN=$(resolve "$PAT")
  echo "-- $RUN"
  python src/nh_to_common.py --glob "$RUN" --expect-epoch 20 --out "$COMMON"
  RUNS+=("$RUN")
done < "$LIST"

echo "== transformed-target runs ($LIST_TT)"
while IFS= read -r PAT; do
  PAT=${PAT%$'\r'}
  [ -n "$PAT" ] || continue
  RUN=$(resolve "$PAT")
  case "$RUN" in
    *logq*)  TR=log ;;
    *sqrtq*) TR=sqrt ;;
    *) echo "ERROR: can't tell transform for $RUN"; exit 3 ;;
  esac
  echo "-- $RUN (--transform $TR)"
  python src/nh_to_common.py --glob "$RUN" --expect-epoch 20 \
    --transform "$TR" --meta "$META" --out "$COMMON"
  RUNS+=("$RUN")
done < "$LIST_TT"

echo "runs (${#RUNS[@]}): ${RUNS[*]}"
[ "${#RUNS[@]}" -eq 14 ] || { echo "ERROR: expected 14 runs"; exit 4; }
case "${RUNS[0]}" in
  bench_c3_h1024_wd1e5_nse_v3_2609_003427) ;;
  *) echo "ERROR: first run should be the h1024 baseline, got ${RUNS[0]}"; exit 4 ;;
esac

python src/eval_protocol.py --data "$COMMON" \
  --assign "$ASSIGN" \
  --runs "${RUNS[@]}" --baseline "${RUNS[0]}" \
  --out "$OUT" --n-boot 500 --plots

echo "== checks"
cat "$OUT/checks.txt"
echo "== registry rows not ok"
grep -v ',ok,' "$COMMON/run_registry.csv" || true
echo "done"
