#!/bin/bash
#SBATCH --job-name=ak_eval_missing
#SBATCH --account=rai
#SBATCH --partition=rai-gpu-grn
#SBATCH --qos=rai-gpu-grn
#SBATCH --output=slurm/logs/ak_eval_missing_%j.out
#SBATCH --error=slurm/logs/ak_eval_missing_%j.err
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH -M granite
# -----------------------------------------------------------------------

set -u   # deliberately NOT -e: one bad run must not kill the other ten

cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm || exit 1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate neuralhydrology

echo "started $(date) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

RUNS=(
  strat_S4_kmeans_cluster_0409_200443
  strat_S5_euclidean_topN_0509_022354
  strat_S6_mahalanobis_topN_0509_103309
  strat_S_rand_n3260_for_euclidean_0609_005604
  strat_S_rand_n4438_for_mahalanobis_0609_022638
  strat_S_rand_n5231_for_kmeans_0609_151832
  lookback_nse_v3_lb730_s43_0409_165253
  lookback_nse_v3_lb730_s44_0409_174234
  strat_R_melt_s43_0509_183300
  strat_R_melt_s44_0509_215818
  bench_nse_cudalstm_h2048_wd1e5_0309_213612
)

ok=0; fail=0
for r in "${RUNS[@]}"; do
  d="runs/$r"
  echo ""
  echo "=============================================================="
  echo "=== $r   $(date +%H:%M:%S)"

  if [[ ! -d "$d" ]]; then
    echo "SKIP: no such run dir"; fail=$((fail+1)); continue
  fi
  if [[ ! -f "$d/model_epoch020.pt" ]]; then
    echo "SKIP: no model_epoch020.pt"; ls "$d" | head; fail=$((fail+1)); continue
  fi
  if [[ -d "$d/test" ]]; then
    echo "SKIP: test/ already exists"; continue
  fi

  nh-run evaluate --run-dir "$d" --epoch 20
  rc=$?

  if [[ $rc -eq 0 && -d "$d/test" ]]; then
    echo "OK  rc=$rc  test/ written"
    ok=$((ok+1))
  else
    echo "FAIL rc=$rc  test/ present: $([[ -d "$d/test" ]] && echo yes || echo no)"
    fail=$((fail+1))
  fi
done

echo ""
echo "=============================================================="
echo "evaluated ok : $ok"
echo "failed/skip  : $fail"
echo ""
echo "=== test/ dirs now present"
for r in "${RUNS[@]}"; do
  printf '%-55s %s\n' "$r" "$([[ -d runs/$r/test ]] && echo HAS_TEST || echo MISSING)"
done
echo "finished $(date)"
