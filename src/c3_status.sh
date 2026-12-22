#!/usr/bin/env bash
# c3_status.sh -- read-only status check for the c3 generation (handoff v20 §7.0)
# Run from the repo root on a granite login node:  bash c3_status.sh
# Changes nothing. Safe to rerun.

set -uo pipefail
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm || exit 1

echo "=== 1. Queue (granite) ==="
squeue -M granite -u u1570455 -o "%.12i %.10P %.28j %.3t %.10M %.11l %R"

echo
echo "=== 2. Job outcomes: original array + the two resubmits ==="
sacct -M granite -j 2083996,2083997,2055738 \
  --format=JobID%18,JobName%22,State%12,ExitCode,NodeList%12,Elapsed -X

echo
echo "=== 3. Did the resubmits land on full H200s (grn027-032), not grn025? ==="
for j in 2083996 2083997; do
  for f in slurm/logs/*_"$j"_*.out; do
    [ -e "$f" ] || continue
    echo "--- $f"
    grep -m3 -i "resuming\|^task=\|Epoch 7 \|Epoch 1 " "$f"
    grep -c "Epoch" "$f" | sed 's/^/epoch lines: /'
  done
done

echo
echo "=== 4. Last epoch on disk, every c3 run dir (want 20 for all clean runs) ==="
for d in runs/bench_c3_* runs/abl_c3_* runs/lookback_c3_*; do
  [ -d "$d" ] || continue
  last=$(ls "$d" 2>/dev/null | grep -o 'model_epoch[0-9]*\.pt' | sort | tail -1)
  printf '%-58s %s\n' "$(basename "$d")" "${last:-NO CHECKPOINT}"
done

echo
echo "=== 5. Timing: seconds per epoch from the two resumed runs (full-GPU benchmark) ==="
for d in runs/bench_c3_ealstm_lb730_2409_230405 runs/lookback_c3_lb1460_*; do
  [ -f "$d/output.log" ] || continue
  echo "--- $d"
  grep -i "Epoch [0-9]* average loss\|Epoch [0-9]* (" "$d/output.log" | tail -3
  ls -l --time-style=+%m-%d_%H:%M "$d"/model_epoch*.pt 2>/dev/null | awk '{print $6, $7}' | tail -4
done
