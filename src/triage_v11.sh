#!/usr/bin/env bash
module load miniconda3 && source activate neuralhydrology
# triage_v11.sh — state of the world since handoff v10 (Aug 27).
# Safe on a login node: no pickle loads except the two guarded checks in §9,
# no evaluation, no training. Run from the repo root.
#
#   cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
#   bash triage_v11.sh 2>&1 | tee triage_$(date +%Y%m%d).txt
#
# Paste the whole output back.

set -u
CUT="2026-08-27 12:00"   # eval-window change point (§5.6)
CARAVAN=/uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN/caravan_unified
USER_ID=u1570455

hdr () { printf '\n\n========== %s ==========\n' "$1"; }

hdr "0. CONTEXT"
date
hostname
pwd
git log --oneline -5 2>/dev/null || echo "(no git)"
echo "--- disk ---"
df -h /uufs/chpc.utah.edu/common/home/johnsonrc-group2 2>/dev/null | tail -2

hdr "1. QUEUE — anything still running?"
squeue -M granite -u "$USER_ID" 2>&1
echo "--- notchpeak too, just in case ---"
squeue -u "$USER_ID" 2>&1 | head -20

hdr "2. SACCT — the four v10 arrays (may have aged out)"
sacct -M granite -u "$USER_ID" --starttime 2026-08-26 \
  --format=JobID%20,JobName%16,State%14,ExitCode,Elapsed%12,MaxRSS%10,End%20 -X 2>&1 | head -80

hdr "3. PRE-FLIGHT GUARDS — did the new scripts assert what they should?"
for pat in ak_temporal_1861891 ak_bench_nse_1861892 ak_bench_nse_1861923 ak_joint_1861305; do
  echo "--- $pat ---"
  grep -h -E "pre-flight|train=|loss=|disjoint|overlap" slurm/logs/${pat}_*.out 2>/dev/null | sort -u | head -12
  echo "(logs found: $(ls slurm/logs/${pat}_*.out 2>/dev/null | wc -l))"
done

hdr "4. LOG FAILURE SCAN — errors in anything written since Aug 27"
find slurm/logs logs -name '*.out' -newermt "2026-08-27" 2>/dev/null \
  | xargs grep -l -E "Traceback|CUDA out of memory|RuntimeError|srun: error|DUE TO TIME LIMIT" 2>/dev/null | head -20
echo "--- last lines of the newest 6 logs ---"
for f in $(ls -t slurm/logs/*.out 2>/dev/null | head -6); do
  echo "### $f"; tail -4 "$f"; echo
done

hdr "5. EPOCH COMPLETION — did they actually finish?"
python src/audit_runs.py --inspect 2>&1 | tail -40 || echo "(audit_runs.py --inspect unsupported; try bare)"

hdr "6. RUN INVENTORY BY FAMILY"
for g in 'bench_*' 'bench_nse*' 'act1_nse*' 'temporal_*' 'joint_*' 'strat_*' 'abl_*' 'finetune_*'; do
  printf '%-16s dirs=%-5s with_test_results=%s\n' "$g" \
    "$(ls -d runs/$g 2>/dev/null | wc -l)" \
    "$(find runs/$g -maxdepth 3 -name test_results.p 2>/dev/null | wc -l)"
done
echo "--- 12 newest run dirs ---"
ls -dt runs/*/ 2>/dev/null | head -12

hdr "7. EVAL FRESHNESS — which runs are scored on the 14 y window?"
echo "scored AFTER  $CUT (14 y): $(find runs -maxdepth 2 -name alaska_eval_metrics.csv -newermt "$CUT" 2>/dev/null | wc -l)"
echo "scored BEFORE $CUT ( 5 y): $(find runs -maxdepth 2 -name alaska_eval_metrics.csv ! -newermt "$CUT" 2>/dev/null | wc -l)"
echo "--- STALE (still on 5 y), first 30 ---"
find runs -maxdepth 2 -name alaska_eval_metrics.csv ! -newermt "$CUT" 2>/dev/null \
  | sed 's|runs/||; s|/alaska_eval_metrics.csv||' | sort | head -30
echo "--- run dirs with NO eval at all, first 20 ---"
for d in runs/*/; do
  [ -f "${d}alaska_eval_metrics.csv" ] || echo "${d}"
done 2>/dev/null | head -20

hdr "8. RANKING CSV — rows, windows, duplicates"
ls -l runs/alaska_eval_ranking.csv* 2>/dev/null
echo "rows: $(wc -l < runs/alaska_eval_ranking.csv 2>/dev/null)"
echo "--- header ---"
head -1 runs/alaska_eval_ranking.csv 2>/dev/null
echo "--- duplicate run names (appended, never pruned — §8.9) ---"
cut -d, -f1 runs/alaska_eval_ranking.csv 2>/dev/null | sort | uniq -d | head -20

hdr "9. *** CRITICAL *** DOES THE FORCING ACTUALLY REACH 2024?"
# The eval window was extended to 30/09/2024 (§5.6) but the ERA5-Land extension
# to 2024 is listed as NOT STARTED (§1, §9). If the forcing stops in 2015 then
# every '14 water year' number in §11 is scored against a partly empty window.
echo "--- akmaritime timeseries: first/last date per file (5 samples) ---"
for f in $(ls $CARAVAN/timeseries/csv/akmaritime/*.csv 2>/dev/null | head -5); do
  echo "$(basename $f): $(sed -n 2p $f | cut -d, -f1)  ->  $(tail -1 $f | cut -d, -f1)  ($(wc -l < $f) rows)"
done
echo "--- the 4 gauges the extension is supposed to recover (§5.1) ---"
for g in 15239900 15209700 15087700 15056560; do
  f=$CARAVAN/timeseries/csv/akmaritime/akmaritime_${g}.csv
  [ -f "$f" ] && echo "$g: $(sed -n 2p $f | cut -d, -f1) -> $(tail -1 $f | cut -d, -f1)" || echo "$g: FILE MISSING"
done
echo "--- a donor file for comparison ---"
df=$(ls $CARAVAN/timeseries/csv/*/[a-z]*_*.csv 2>/dev/null | grep -v akmaritime | head -1)
[ -n "${df:-}" ] && echo "$(basename $df): $(sed -n 2p $df | cut -d, -f1) -> $(tail -1 $df | cut -d, -f1)"
echo "--- header of one akmaritime file (which columns exist?) ---"
head -1 $CARAVAN/timeseries/csv/akmaritime/$(ls $CARAVAN/timeseries/csv/akmaritime | head -1) 2>/dev/null

echo "--- pickle timestep count: 1826 = 5 y, ~5114 = 14 y (2 runs only) ---"
python - <<'PY' 2>&1 | tail -20
import glob, pickle, os
cands = sorted(glob.glob('runs/strat_R_melt*/test/model_epoch*/test_results.p')) \
      + sorted(glob.glob('runs/bench_cudalstm_h1024_wd1e5_nse_v3*/test/model_epoch*/test_results.p'))
for p in cands[:2]:
    try:
        d = pickle.load(open(p, 'rb'))
        b = sorted(d)[0]
        xr_ = d[b]['1D']['xr']
        print(os.path.dirname(p), '| basins:', len(d), '| dates:', xr_.sizes.get('date'),
              '|', str(xr_.date.values[0])[:10], '->', str(xr_.date.values[-1])[:10])
    except Exception as e:
        print(p, 'ERR', type(e).__name__, e)
PY

hdr "10. WINDOW CONSISTENCY — eval script vs notebook (§5.6)"
grep -n "test_start_date\|test_end_date\|MIN_N\|MARITIME_LIST" src/eval_alaska.py | head -15
echo "--- notebook 10 cell 2 ---"
grep -n "2015\|2024" notebooks/10_alaska_evaluation.ipynb 2>/dev/null | head -10

hdr "11. RESULT TABLES — what exists, how stale"
ls -l figures/tables/ 2>/dev/null
for f in figures/tables/*.csv; do
  [ -f "$f" ] && echo "$(basename $f): $(( $(wc -l < "$f") - 1 )) rows"
done 2>/dev/null
echo "--- regime labels wired in yet? (§6.3) ---"
grep -n "REGIME_CANDIDATES" -A 8 src/build_result_tables.py 2>/dev/null | head -15

hdr "12. FIGURES DIR — what would need clearing"
find figures -maxdepth 2 -type d 2>/dev/null | head -20
echo "png/pdf count: $(find figures -name '*.png' -o -name '*.pdf' 2>/dev/null | wc -l)"
find figures -name '*.png' -o -name '*.pdf' 2>/dev/null | head -15

hdr "DONE"
