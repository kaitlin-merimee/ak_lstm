#!/bin/bash
#SBATCH -A civil-np
#SBATCH -p civil-np
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 4:00:00
#SBATCH -J score_donor
#SBATCH -o /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm/logs/score_donor_%j.out
# Score zero-shot donor v4 runs (Tier 1, no Alaska data in training):
#   1. convert every donor run that has a zero-shot score file
#   2. all runs vs S0_global_all (plus full-input statics_embed zero-shot and T0 for context)
#   3. each pool vs its size-matched random control (pre-registered nb09 comparison)
#   5. src/donor_summary.py: managed removed, by regime, paired vs S0, pool vs control
# Submit after the zero-shot array:  sbatch --dependency=afterany:16664003 slurm/score_donor_zs.sh
# Safe to rerun later as more donor runs finish (overwrites the eval dirs).
set -uo pipefail
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
PY=$HOME/.conda/envs/neuralhydrology/bin/python
OUT=results/common_gate_v4            # shared observations + Fourier benchmarks live here
EV=results/eval_donor_v4
ASSIGN=data/protocol/basin_assignments_v4.csv
REF=bench_fourier_ridge_loo           # Tier-1 regionalised Fourier reference
SE0=abl_c3_statics_embed_2809_021525  # full-input zero-shot (same donors as S0, + SWE/soil)
T0=bench_c3_h1024_wd1e5_nse_v3_2609_003427
NBOOT=500
mkdir -p "$EV"
step(){ echo; echo "== $(date '+%F %T') $*"; }
STATUS=()

step "1. convert donor runs with a zero-shot score"
RUNS=()
for f in results/donor_v4_zs/donorv4_*.csv; do
  r=$(basename "$f" .csv)
  [ -f "runs/$r/model_epoch020.pt" ] || continue
  if $PY src/nh_to_common.py --glob "$r" --expect-epoch 20 --out "$OUT"; then RUNS+=("$r")
  else STATUS+=("convert $r FAILED"); fi
done
echo "converted ${#RUNS[@]} donor runs"
[ ${#RUNS[@]} -gt 0 ] || { echo "nothing to score"; exit 1; }

step "2. all donor runs vs S0_global_all"
S0=$(printf '%s\n' "${RUNS[@]}" | grep -E '_S0_global_all_[0-9]{4}_[0-9]{6}$' | head -1)
echo "S0 = $S0"
$PY src/eval_protocol.py --data "$OUT" --assign "$ASSIGN" \
    --runs "$REF" "$SE0" "$T0" "${RUNS[@]}" \
    --baseline "$S0" --reference "$REF" --n-boot $NBOOT --out "$EV/all_vs_S0" \
  || STATUS+=("all_vs_S0 FAILED")

step "3. each pool vs its size-matched control"
for c in "${RUNS[@]}"; do
  [[ $c == *_X_rand_n*_for_* ]] || continue
  key=$(echo "$c" | sed -E 's/^donorv4_([a-z]+_s[0-9]+)_X_rand_n[0-9]+_for_(.*)_[0-9]{4}_[0-9]{6}$/\1 \2/')
  tier=${key%% *}; pool=${key#* }
  p=$(printf '%s\n' "${RUNS[@]}" | grep -E "^donorv4_${tier}_${pool}_[0-9]{4}_[0-9]{6}$" | head -1)
  if [ -z "$p" ]; then echo "no pool run for $c (not scored yet?)"; continue; fi
  echo "--- $pool ($tier): $p vs $c"
  $PY src/eval_protocol.py --data "$OUT" --assign "$ASSIGN" \
      --runs "$p" "$c" "$REF" --baseline "$c" --reference "$REF" \
      --n-boot $NBOOT --out "$EV/pair_${tier}_${pool}" \
    || STATUS+=("pair $pool FAILED")
done

step "4. summaries"
for d in "$EV"/*/; do
  echo; echo "--- $d"
  [ -f "$d/summary.csv" ] && column -s, -t < "$d/summary.csv" | cut -c1-240
done
echo; echo "--- per_gauge.csv columns (for the regime / managed-removed summary):"
head -3 "$EV/all_vs_S0/per_gauge.csv" 2>/dev/null | cut -c1-400

step "5. regime / managed-removed summary"
$PY src/donor_summary.py --per-gauge "$EV/all_vs_S0/per_gauge.csv" --out "$EV/summary" \
  || STATUS+=("donor_summary FAILED")

step "SUMMARY"
if [ ${#STATUS[@]} -eq 0 ]; then echo "all blocks OK"; else printf '%s\n' "${STATUS[@]}"; fi
