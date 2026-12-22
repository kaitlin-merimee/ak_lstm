#!/bin/bash
#SBATCH -A civil-np
#SBATCH -p civil-np
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 5:00:00
#SBATCH -J score_nov02
#SBATCH -o /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm/logs/score_nov02_%j.out
# Nov 2 scoring: (1) gate rescore incl. nosoil T2 -> report, strata, hydrographs, loo_vs_fourier
#                (2) joint v4: fold merge -> paired vs sequential spatial5 head+LSTM
#                (3) Tier-2 ceiling: convert -> paired vs bench_fourier_insample
# Submit via slurm/kickoff_nov02.sh (it adds the nosoil t2 line to score_gate_v4.sh first).
# Blocks run independently: a failure in one is reported and the next still runs.
set -uo pipefail
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
PY=$HOME/.conda/envs/neuralhydrology/bin/python
OUT=results/common_gate_v4
EVAL=results/eval_gate_v4
ASSIGN=data/protocol/basin_assignments_v4.csv
T0=bench_c3_h1024_wd1e5_nse_v3_2609_003427
SE0=abl_c3_statics_embed_2809_021525          # statics_embed zero-shot (joint/ceiling base)
NBOOT=500
step(){ echo; echo "== $(date '+%F %T') $*"; }
runs_for(){ ls "$OUT" | grep -E '\.(parquet|csv\.gz)$' | sed -E 's/\.(parquet|csv\.gz)$//' | grep -E "$1" | sort | tr '\n' ' '; }
STATUS=()

# keep the Oct 21 outputs for comparison
for d in report strata hydrographs loo_vs_fourier; do
  [ -d "$EVAL/$d" ] && [ ! -d "$EVAL/${d}_pre_nov02" ] && cp -r "$EVAL/$d" "$EVAL/${d}_pre_nov02"
done

# ---------- 1. gate rescore ----------
step "1a. score_gate_v4.sh (with nosoil t2)"
if grep -qE '^nosoil +abl_c3_nosoil_2709_020634 +t2_lstm' slurm/score_gate_v4.sh \
   && bash slurm/score_gate_v4.sh; then
  echo "nosoil files in $OUT: $(ls $OUT | grep -c nosoil) (expect 6: t1+t2 x loo/spatial5/alleligible)"
  step "1b. loo_vs_fourier (all LOO runs incl. nosoil)"
  LOO=$(runs_for '^ft_t[123]_.*_loo$')
  echo "LOO runs: $LOO"
  $PY src/eval_protocol.py --data "$OUT" --assign "$ASSIGN" \
      --runs bench_fourier_ridge_loo bench_fourier_knn_loo bench_fourier_insample "$T0" $LOO \
      --baseline bench_fourier_ridge_loo --reference bench_fourier_ridge_loo \
      --n-boot $NBOOT --out "$EVAL/loo_vs_fourier" || STATUS+=("1b loo_vs_fourier FAILED")
  step "1c. gate_report"
  $PY src/gate_report.py || STATUS+=("1c gate_report FAILED")
  step "1d. gate_strata + gate_hydrographs"
  $PY src/gate_strata.py && $PY src/gate_hydrographs.py || STATUS+=("1d strata/hydro FAILED")
else
  STATUS+=("1a score_gate_v4 FAILED or nosoil t2 line missing")
fi

# ---------- 2. joint v4 ----------
step "2a. convert statics_embed zero-shot + merge joint folds"
$PY src/nh_to_common.py --glob "$SE0" --expect-epoch 20 --out "$OUT" || STATUS+=("2a SE0 convert FAILED")
if $PY src/nh_to_common.py --glob 'joint_v4_sp5_*' --merge joint_v4_sp5 --expect-epoch 20 --out "$OUT"; then
  step "2b. gauge counts in the merged joint file"
  $PY - <<'EOF'
import glob, pandas as pd
for f in glob.glob('results/common_gate_v4/joint_v4_sp5.parquet') + glob.glob('results/common_gate_v4/joint_v4_sp5.csv.gz'):
    df = pd.read_parquet(f) if f.endswith('.parquet') else pd.read_csv(f)
    print(f, df.shape)
    print('columns:', list(df.columns))
    idc = [c for c in df.columns if any(k in c.lower() for k in ('basin', 'gauge', 'station'))]
    runc = [c for c in df.columns if c.lower() in ('run', 'run_id', 'run_name', 'source_run')]
    if idc:
        print('unique gauges:', df[idc[0]].nunique(), '(expect 48)')
        if runc:
            print(df.groupby(runc[0])[idc[0]].nunique().to_string(), '\n(expect 10/10/10/9/9)')
EOF
  step "2c. joint vs sequential spatial5 head+LSTM (Fourier spatial5 reference)"
  $PY src/eval_protocol.py --data "$OUT" --assign "$ASSIGN" \
      --runs joint_v4_sp5 ft_t2_statics_embed_spatial5 "$SE0" "$T0" bench_fourier_ridge_spatial5 \
      --baseline ft_t2_statics_embed_spatial5 --reference bench_fourier_ridge_spatial5 \
      --n-boot $NBOOT --out "$EVAL/joint_vs_seq_spatial5" || STATUS+=("2c joint eval FAILED")
else
  STATUS+=("2a joint merge FAILED")
fi

# ---------- 3. Tier-2 ceiling ----------
step "3a. convert ceiling runs (epoch-8 weights)"
if $PY src/nh_to_common.py --glob 'ceiling_*' --expect-epoch 8 --out "$OUT"; then
  CEIL=$(runs_for '^ceiling_')
  echo "ceiling runs: $CEIL"
  step "3b. ceiling vs Fourier own-record (Tier 2), with held-out statics_embed for the gap"
  $PY src/eval_protocol.py --data "$OUT" --assign "$ASSIGN" \
      --runs bench_fourier_insample ft_t2_statics_embed_loo "$SE0" "$T0" $CEIL \
      --baseline bench_fourier_insample --reference bench_fourier_insample \
      --n-boot $NBOOT --out "$EVAL/ceiling_vs_fourier_insample" || STATUS+=("3b ceiling eval FAILED")
else
  STATUS+=("3a ceiling convert FAILED")
fi

step "SUMMARY"
if [ ${#STATUS[@]} -eq 0 ]; then echo "all blocks OK"; else printf '%s\n' "${STATUS[@]}"; fi
ls -lt "$EVAL" | head -20
