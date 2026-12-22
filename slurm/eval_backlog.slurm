#!/bin/bash
#SBATCH --job-name=ak_eval_backlog
#SBATCH --account=civil-np
#SBATCH --partition=civil-np
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --output=slurm/logs/ak_eval_backlog_%j.out
#SBATCH --error=slurm/logs/ak_eval_backlog_%j.out

# Scores the runs that build_result_tables.py reported as having no metrics:
#   6 similarity arms (S4/S5/S6 + size-matched controls)
#   4 seed replicates (lb730 s43/s44, R_melt s43/s44)
#   1 h2048 rerun
#
# The 5 akonly folds are deliberately NOT here. eval_alaska.py overwrites
# test_basin_file with all 93 gauges, so scoring them that way gives in-sample
# numbers (v12 §3.5). They need the held-out fold treatment instead.
#
# BEFORE SUBMITTING: diff the SBATCH block above against slurm/eval_alaska.slurm
# and take that script's partition / account / resource lines verbatim.

set -uo pipefail   # not -e: one failing glob should not kill the rest

module load miniconda3
source activate neuralhydrology

cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm

echo "started $(date) on $(hostname)"

run_eval () {
  local pattern="$1"
  echo
  echo "=== $pattern"
  local n
  n=$(ls -d $pattern 2>/dev/null | wc -l)
  echo "    matches $n run dirs"
  if [[ "$n" -eq 0 ]]; then
    echo "    SKIP (nothing matched)"
    return
  fi
  ls -d $pattern
  python src/eval_alaska.py --glob "$pattern" --force
  echo "    rc=$?"
}

# One call per pattern -- glob has no brace expansion (v12 gotcha #6).
run_eval 'runs/strat_S4_kmeans_cluster_*'
run_eval 'runs/strat_S5_euclidean_topN_*'
run_eval 'runs/strat_S6_mahalanobis_topN_*'
run_eval 'runs/strat_S_rand_n3260_for_euclidean_*'
run_eval 'runs/strat_S_rand_n4438_for_mahalanobis_*'
run_eval 'runs/strat_S_rand_n5231_for_kmeans_*'
run_eval 'runs/lookback_nse_v3_lb730_s43_*'
run_eval 'runs/lookback_nse_v3_lb730_s44_*'
run_eval 'runs/strat_R_melt_s43_*'
run_eval 'runs/strat_R_melt_s44_*'
run_eval 'runs/bench_nse_cudalstm_h2048_wd1e5_*'

echo
echo "=== which of these now have metrics"
for d in runs/strat_S[456]_* runs/strat_S_rand_n[345]* \
         runs/lookback_nse_v3_lb730_s4[34]_* runs/strat_R_melt_s4[34]_* \
         runs/bench_nse_cudalstm_h2048_wd1e5_*; do
  [ -d "$d" ] || continue
  if [ -f "$d/alaska_eval_metrics.csv" ]; then
    printf 'OK      %-52s rows=%s\n' "$(basename $d)" \
      "$(($(wc -l < "$d/alaska_eval_metrics.csv")-1))"
  else
    printf 'MISSING %s\n' "$(basename $d)"
  fi
done

echo
echo "=== rebuilding tables"
python src/build_result_tables.py --basins data/basin_lists/maritime_eval_v2.txt

echo "finished $(date)"
