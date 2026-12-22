#!/bin/bash
# check_nov02.sh — read-only status + output check for the Nov 2 writing kickoff.
# Light enough for a login node (squeue/sacct/ls/head/grep only; no python).
# Run from notchpeak:   bash slurm/check_nov02.sh 2>&1 | tee logs/check_nov02.txt
REPO=/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
cd "$REPO" || { echo "repo not found"; exit 1; }
U=u1570455
hr(){ printf '\n===== %s =====\n' "$1"; }

hr "1. Queue"
for c in granite notchpeak; do
  echo "--- $c"
  squeue -M $c -u $U -o "%.20i %.14P %.40j %.2t %.11M %R"
done

hr "2. Accounting since Oct 27 (allocations only)"
for c in granite notchpeak; do
  echo "--- $c"
  sacct -M $c -u $U -S 2026-10-27 -X -n \
    -o JobID%22,JobName%32,Partition%16,State%14,Elapsed,ExitCode | grep -v PENDING
done

hr "3. Donor v4 by manifest task (DONE = model_epoch020.pt present)"
done_n=0; i=0
while read -r cfg wd; do
  i=$((i+1))
  tier=$(basename "$(dirname "$cfg")")          # e.g. fcast_s42
  arm=$(basename "$cfg" .yml); arm=${arm#strat_} # e.g. R_melt
  d=$(ls -d runs/donorv4_${tier}_${arm}_[0-9]* 2>/dev/null | tail -1)
  if [ -z "$d" ]; then st="not started"
  elif [ -f "$d/model_epoch020.pt" ]; then st="DONE"; done_n=$((done_n+1))
  else last=$(ls "$d"/model_epoch*.pt 2>/dev/null | tail -1); st="running/partial (${last##*/})"; fi
  printf '%3d  %-10s %-34s %-26s %s\n' "$i" "$tier" "$arm" "$st" "${d##*/}"
done < configs/donor_v4/train_manifest.txt
echo "finished: $done_n / $i"

hr "4. Donor log errors (2228345, 2255466)"
grep -l -E "Traceback|Error|out of memory|CANCELLED|TIME LIMIT" \
  slurm/logs/donor_v4_2228345_*.out slurm/logs/donor_v4_2255466_*.out 2>/dev/null || echo "none"

hr "5. Joint scoring 16528634"
ls logs/*16528634* 2>/dev/null
tail -15 logs/joint_eval_16528634.out 2>/dev/null
echo "--- joint run dirs"; ls -d runs/joint_v4_sp5_* 2>/dev/null
echo "--- newest files in results/"; ls -lt results | head -12

hr "6. Tier-2 ceiling (16507084)"
if [ -f results/ceiling_ranking.csv ]; then
  wc -l results/ceiling_ranking.csv
  column -s, -t < results/ceiling_ranking.csv | cut -c1-260
else echo "results/ceiling_ranking.csv missing"; fi

hr "7. Gate rescore outputs (16507085)"
ls -lt results/common_gate_v4 | head -8
ls -lt results/eval_gate_v4 | head -12
ls results/common_gate_v4 | grep -c nosoil

hr "8. Exact submit lines of earlier scoring jobs (to replay)"
sacct -M notchpeak -X -j 16416719,16416851,16507084,16507085,16528634,16417130 \
  -o JobID%12,JobName%24,SubmitLine%500 2>/dev/null

hr "9. CLI arguments of the scoring scripts"
for f in eval_alaska nh_to_common eval_protocol gate_report gate_strata; do
  echo "--- src/$f.py"
  grep -n "add_argument" src/$f.py 2>/dev/null | sed 's/^/   /'
done
echo "--- slurm/score_gate_v4.sh"; cat slurm/score_gate_v4.sh 2>/dev/null | head -60

hr "10. Housekeeping"
squeue -M granite -j 2212851 -h -o "%i %t %R" 2>/dev/null | head -3   # lb1460 gate
echo "conda init block in ~/.bashrc: $(grep -c '>>> conda initialize' ~/.bashrc)"
git -C "$REPO" status --short | head -20
git -C "$REPO" log --oneline -5
df -h /uufs/chpc.utah.edu/common/home/johnsonrc-group2 2>/dev/null | tail -1
