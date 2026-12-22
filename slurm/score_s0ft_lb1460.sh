#!/bin/bash
#SBATCH -A civil-np
#SBATCH -p civil-np
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -J score_s0ft_lb1460
#SBATCH -o logs/score_s0ft_lb1460_%j.out
# Score (a) the S0 forecastable seed-42 head+LSTM fine-tunes (42 LOO + 5 spatial5) and
#       (b) what exists of lb1460 (head-only complete; head+LSTM LOO partial, 18 of 42).
# Same merge + eval_protocol calls as slurm/score_gate_v4.sh, but only for these runs, into their own
# eval dirs, and a failed step does not stop the rest. Does not touch the existing gate eval dirs.
#   sbatch slurm/score_s0ft_lb1460.sh
set -uo pipefail
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
PY=$HOME/.conda/envs/neuralhydrology/bin/python
OUT=results/common_gate_v4
EVAL=results/eval_gate_v4
ASSIGN=data/protocol/basin_assignments_v4.csv
NBOOT=500
FAILED=()
step() { echo; echo "== $(date +%H:%M:%S) $*"; "$@"; rc=$?; [ $rc -ne 0 ] && { echo "!! FAILED (exit $rc): $*"; FAILED+=("$*"); }; return 0; }
have() { ls "$OUT" | sed -E 's/\.(parquet|csv\.gz)$//' | grep -E "$1" | sort | tr '\n' ' '; }

merge() {  # short  base-run-dir  tier  scheme
  local n; n=$(ls -d runs/finetune_${2}_${3}_${4}_*/ 2>/dev/null | wc -l)
  echo; echo "== merge ft_${3%%_*}_${1}_${4}: $n fold dirs"
  [ "$n" -eq 0 ] && { echo "   (none, skipped)"; return 0; }
  step $PY src/nh_to_common.py --glob "finetune_${2}_${3}_${4}_*" --merge "ft_${3%%_*}_${1}_${4}" --expect-epoch 8 --out "$OUT"
}

S0RUN=donorv4_fcast_s42_S0_global_all_2310_134113
LB=lookback_c3_lb1460_2909_184226
merge S0fcast "$S0RUN" t2_lstm loo
merge S0fcast "$S0RUN" t2_lstm spatial5
merge lb1460  "$LB"    t1_head loo
merge lb1460  "$LB"    t1_head spatial5
merge lb1460  "$LB"    t2_lstm loo          # partial: 18 of 42 folds

# ---- (a) S0 ladder: zero-shot -> fine-tuned spatial5 -> fine-tuned LOO, with the statics_embed equivalents
S0ZS=$(have "^${S0RUN}$")
R="$S0ZS $(have '^ft_t2_S0fcast_(loo|spatial5)$') $(have '^abl_c3_statics_embed_[0-9_]+$') $(have '^ft_t2_statics_embed_(loo|spatial5)$') $(have '^bench_fourier_ridge_(loo|spatial5)$')"
echo; echo "S0 ladder runs: $R"
if [ -n "$S0ZS" ]; then
  step $PY src/eval_protocol.py --data "$OUT" --assign "$ASSIGN" --runs $R --baseline $S0ZS --out "$EVAL/s0ft_vs_s0zs" --n-boot $NBOOT
else
  echo "!! S0 zero-shot predictions not found in $OUT"; FAILED+=("S0 zero-shot missing")
fi

# ---- (b) lookback, fine-tuned LOO: 365 (h1024) vs 730 vs 1460, head-only and head+LSTM
R=$(have '^ft_t[12]_(h1024|lb730|lb1460)_loo$')
echo; echo "lookback runs: $R"
step $PY src/eval_protocol.py --data "$OUT" --assign "$ASSIGN" --runs $R --baseline ft_t2_h1024_loo --out "$EVAL/lookback_loo" --n-boot $NBOOT

# ---- S0 ladder on identical gauges (paired steps)
step $PY src/ladder.py --rung "zero-shot=^${S0RUN}$" --rung 'spatial=^ft_t2_S0fcast_spatial5$' --rung 'LOO=^ft_t2_S0fcast_loo$' --out results/ladder_S0

echo; echo "===================================================="
if [ ${#FAILED[@]} -eq 0 ]; then echo "all steps OK"; else printf 'FAILED: %s\n' "${FAILED[@]}"; fi
ls -d "$EVAL"/s0ft_vs_s0zs "$EVAL"/lookback_loo results/ladder_S0 2>/dev/null
