#!/bin/bash
#SBATCH -A civil-np
#SBATCH -p civil-np
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH -J score_gate_v4
#SBATCH -o /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm/logs/score_gate_v4_%j.out
# Score the v4 fine-tune gate with the common evaluation protocol (v0.4).
# Excludes nosoil T2 (13/48) and lb1460 (not run) -- add them to LIST and rerun when they land.
set -euo pipefail
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
PY=$HOME/.conda/envs/neuralhydrology/bin/python
OUT=results/common_gate_v4
EVAL=results/eval_gate_v4
ASSIGN=data/protocol/basin_assignments_v4.csv
T0=bench_c3_h1024_wd1e5_nse_v3_2609_003427
NBOOT=500
mkdir -p "$OUT" "$EVAL"

echo "== $(date) T0 baseline"
$PY src/nh_to_common.py --glob "$T0" --expect-epoch 20 --out "$OUT"

# short-name  base-run-dir  tier
while read -r short base tier; do
  [ -z "$short" ] && continue
  t=${tier%%_*}                                   # t1 / t2 / t3
  for sch in loo spatial5 alleligible; do
    name=ft_${t}_${short}_${sch}
    echo "== $(date) merge $name"
    $PY src/nh_to_common.py --glob "finetune_${base}_${tier}_${sch}_*" \
        --merge "$name" --expect-epoch 8 --out "$OUT"
  done
done <<'LIST'
h1024           bench_c3_h1024_wd1e5_nse_v3_2609_003427            t1_head
h1024           bench_c3_h1024_wd1e5_nse_v3_2609_003427            t2_lstm
fconly          bench_c3_fconly_h1024_wd1e5_nse_v3_2509_001646     t1_head
fconly          bench_c3_fconly_h1024_wd1e5_nse_v3_2509_001646     t2_lstm
fcstatics       bench_c3_fcstatics_h1024_wd1e5_nse_v3_2509_090135  t1_head
fcstatics       bench_c3_fcstatics_h1024_wd1e5_nse_v3_2509_090135  t2_lstm
fcstatics_embed abl_c3_fcstatics_embed_2609_081010                 t1_head
fcstatics_embed abl_c3_fcstatics_embed_2609_081010                 t2_lstm
fcstatics_embed abl_c3_fcstatics_embed_2609_081010                 t3_full
statics_embed   abl_c3_statics_embed_2809_021525                   t1_head
statics_embed   abl_c3_statics_embed_2809_021525                   t2_lstm
statics_embed   abl_c3_statics_embed_2809_021525                   t3_full
ealstm          bench_c3_ealstm_lb730_resumed                      t1_head
ealstm          bench_c3_ealstm_lb730_resumed                      t2_lstm
lb730           lookback_c3_lb730_2809_102004                      t1_head
lb730           lookback_c3_lb730_2809_102004                      t2_lstm
forecastable    abl_c3_forecastable_2609_230547                    t1_head
forecastable    abl_c3_forecastable_2609_230547                    t2_lstm
nosve           abl_c3_nosve_2709_072322                           t1_head
nosve           abl_c3_nosve_2709_072322                           t2_lstm
nosoil          abl_c3_nosoil_2709_020634                          t1_head
nosoil          abl_c3_nosoil_2709_020634                          t2_lstm
LIST

runs_for () {  # $1 = regex on run name
  ls "$OUT" | grep -E '\.(parquet|csv\.gz)$' | sed -E 's/\.(parquet|csv\.gz)$//' | grep -E "$1" | sort | tr '\n' ' '
}

for sch in loo spatial5; do
  ALL=$(runs_for "^ft_t[123]_.*_${sch}$")
  echo "== $(date) eval ${sch}_vs_t0: $ALL"
  $PY src/eval_protocol.py --data "$OUT" --assign "$ASSIGN" --runs $T0 $ALL \
      --baseline $T0 --out "$EVAL/${sch}_vs_t0" --n-boot $NBOOT --plots
  for t in t1 t2; do
    R=$(runs_for "^ft_${t}_.*_${sch}$")
    echo "== $(date) eval ${sch}_vs_h1024_${t}: $R"
    $PY src/eval_protocol.py --data "$OUT" --assign "$ASSIGN" --runs $R \
        --baseline ft_${t}_h1024_${sch} --out "$EVAL/${sch}_vs_h1024_${t}" --n-boot $NBOOT
  done
done

ALL=$(runs_for "^ft_t[123]_.*_alleligible$")
echo "== $(date) eval alleligible_vs_t0"
$PY src/eval_protocol.py --data "$OUT" --assign "$ASSIGN" --runs $T0 $ALL \
    --baseline $T0 --out "$EVAL/alleligible_vs_t0" --n-boot 200
echo "== $(date) done"
