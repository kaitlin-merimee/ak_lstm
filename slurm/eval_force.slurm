#!/bin/bash

#SBATCH --job-name=eval_force
#SBATCH --account=rai
#SBATCH --partition=rai-gpu-grn
#SBATCH --qos=rai-gpu-grn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=196G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --output=slurm/logs/eval_force_%j.out

set -euo pipefail
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm

for g in 'lookback_nse_v3_lb730_s4*' 'strat_S*' 'strat_R_melt_s4*'; do
  echo "=== $g"
  python src/eval_alaska.py --glob "$g" --force-eval
done

python src/build_result_tables.py --basins data/basin_lists/maritime_eval_v2.txt

python - <<'PY'
import pandas as pd
t = pd.read_csv('figures/tables/t1_benchmarks_architecture.csv')
m = t[t.group.astype(str).str.contains('lb730|nse_v3', na=False)]
print(m[['group','seq_length','NSE_ow_n','NSE_ow_median']].to_string(index=False))
PY
