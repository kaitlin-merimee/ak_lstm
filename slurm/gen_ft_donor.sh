#!/bin/bash
# gen_ft_donor.sh - head+LSTM fine-tune configs for a donor backbone, cloned from the gate's
# statics_embed t2_lstm LOO + spatial5 configs. Only base_run_dir and experiment_name change
# (same folds, lr, epochs, dates as the gate). Writes nothing outside configs/ft_donor_v4*.
# Usage (repo root): bash slurm/gen_ft_donor.sh [NEW_RUN] [TAG]
set -euo pipefail
OLD=abl_c3_statics_embed_2809_021525
NEW=${1:-donorv4_fcast_s42_S0_global_all_2310_134113}
TAG=${2:-S0_fcast_s42}
OUT=configs/ft_donor_v4/t2_lstm
MAN=configs/ft_donor_v4_${TAG}.txt
[ -f "runs/$NEW/model_epoch020.pt" ] || { echo "ERROR: runs/$NEW/model_epoch020.pt not found"; exit 1; }
mkdir -p "$OUT"; : > "$MAN"
n=0
for src in $(cat configs/ft_gate_v4_main*.txt | awk '{print $1}' | grep -E "/ft_t2_lstm_${OLD}_(loo|spatial5)_" | sort -u); do
  [ -f "$src" ] || { echo "ERROR: missing $src"; exit 1; }
  dst="$OUT/$(basename "$src" | sed "s/$OLD/$NEW/")"
  sed "s/$OLD/$NEW/g" "$src" > "$dst"
  # contract: exactly two lines differ (base_run_dir, experiment_name)
  d=$(diff "$src" "$dst" | grep -c '^>' || true)
  [ "$d" -eq 2 ] || { echo "ERROR: $dst differs from source in $d lines (expected 2)"; exit 1; }
  echo "$dst" >> "$MAN"; n=$((n+1))
done
[ "$n" -gt 0 ] || { echo "ERROR: no statics_embed t2_lstm loo/spatial5 configs found in configs/ft_gate_v4_main*.txt"; exit 1; }
echo "wrote $n configs -> $OUT ; manifest $MAN"
echo "LOO: $(grep -c _loo_ "$MAN")   spatial5: $(grep -c _spatial5_ "$MAN")   (gate had 42 LOO + 5 spatial5)"
echo "--- example diff ---"; s1=$(cat configs/ft_gate_v4_main*.txt | awk '{print $1}' | grep -E "/ft_t2_lstm_${OLD}_spatial5_" | sort -u | head -1)
diff "$s1" "$OUT/$(basename "$s1" | sed "s/$OLD/$NEW/")" || true
