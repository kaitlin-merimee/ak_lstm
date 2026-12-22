#!/bin/bash
# Read-only status check for ak_lstm (v28 handoff jobs). Login-node safe:
# squeue / sacct / ls / grep / tail only. Run:  bash check_oct26.sh 2>&1 | tee logs/check_oct26.txt
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm || exit 1
hr(){ printf '\n===== %s =====\n' "$1"; }

hr "Queue (granite + notchpeak)"
squeue -M granite,notchpeak -u u1570455 -o "%.20i %.12P %.32j %.2t %.10M %.25R"

hr "sacct state counts per job (empty = records aged out; disk checks below are ground truth)"
for j in 2218761 2218764 2228712 2203885 2212851 2218571; do
  printf '%-8s ' "$j"
  sacct -M granite -j "$j" -X -n -o State 2>/dev/null | awk '{print $1}' | sort | uniq -c | tr -s ' \n' ' '
  echo
done

hr "Donor smoke 2218761 (want: pre-flight ok / Device cuda:0 / OK runs/donorv4_SMOKE_...)"
tail -n 20 slurm/logs/donor_v4_2218761_1.out 2>/dev/null || echo "no smoke log"
ls -d runs/donorv4_SMOKE_* 2>/dev/null

hr "Donor v4 array 2218764 on disk"
echo "dirs (excl. smoke):      $(ls -d runs/donorv4_* 2>/dev/null | grep -v SMOKE | wc -l)"
echo "epoch-20 complete:       $(ls runs/donorv4_*/model_epoch020.pt 2>/dev/null | grep -v SMOKE | wc -l) / 174"
echo "-- completed runs:"
for f in runs/donorv4_*/model_epoch020.pt; do [ -e "$f" ] && basename "$(dirname "$f")"; done | grep -v SMOKE
echo "-- logs with errors:"
grep -l -E "Traceback|Error|out of memory|exit 3" slurm/logs/donor_v4_2218764_*.out 2>/dev/null | head -20

hr "Joint 2228712 (5 spatial folds, want model_epoch020.pt each)"
for k in 1 2 3 4 5; do
  d=$(ls -d runs/joint_v4_sp5_${k}_* 2>/dev/null | head -1)
  if [ -z "$d" ]; then echo "fold $k: no run dir"; continue; fi
  last=$(ls "$d"/model_epoch*.pt 2>/dev/null | tail -1)
  echo "fold $k: $(basename "$d")  latest=$(basename "${last:-none}")"
done
for f in slurm/logs/*2228712*; do [ -e "$f" ] && { echo "-- $f"; tail -n 3 "$f"; }; done

hr "nosoil T2 (2203885) + lb1460 gate (2212851)"
grep -h "Device\|Could not resolve\|evaluating epoch\|OK runs" logs/ft_2212851_*.out 2>/dev/null | sort | uniq -c | head
echo "lb1460 fine-tune dirs: $(ls -d runs/finetune_*lb1460* 2>/dev/null | wc -l) / 95"
echo "nosoil t2 dirs:        $(ls -d runs/finetune_*nosoil*t2_lstm* 2>/dev/null | wc -l) / 48"

hr "Tier-2 ceiling smoke 2218571"
tail -n 8 logs/ceil_smoke_2218571.out 2>/dev/null || echo "no log"
echo "ceiling run dirs: $(ls -d runs/ceiling_* 2>/dev/null | wc -l)"
[ -f results/ceiling_ranking_smoke.csv ] && { wc -l results/ceiling_ranking_smoke.csv; head -3 results/ceiling_ranking_smoke.csv; }

hr "Unread Oct 21 outputs"
head -40 results/eval_gate_v4/strata/strata.txt 2>/dev/null || echo "no strata.txt"
echo "hydrograph pngs: $(ls results/eval_gate_v4/hydrographs/*.png 2>/dev/null | wc -l)"
tail -n 30 logs/lb730hist_16417130.out 2>/dev/null || echo "no lb730hist log"

hr "find_spires 16433160"
head -40 logs/find_spires_16433160.out 2>/dev/null || echo "no log"

hr "Housekeeping"
echo "conda init block in ~/.bashrc: $(grep -c '>>> conda initialize' ~/.bashrc)  (nonzero -> run: conda init --reverse bash)"
df -h /uufs/chpc.utah.edu/common/home/johnsonrc-group2 2>/dev/null | tail -1
