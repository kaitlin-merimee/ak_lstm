#!/bin/bash
#SBATCH -A civil-np -p civil-np --qos=civil-np -n 1 -c 8 --mem=64G -t 8:00:00 -J field_tonight -o slurm/logs/%x_%j.out
# Everything from basins to the ADCP vs LSTM plots, after field_basins_dem.slurm. Safe to resubmit.
set -eo pipefail
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
PY=$HOME/.conda/envs/neuralhydrology/bin/python
[ -f data/field2026/dem_polygons.gpkg ] || echo "WARNING: no DEM basins; small creeks will use the coarse fabric or drop out"
$PY src/field_points.py
$PY src/field_basins.py --reference none
$PY src/field_inputs.py --check-n 20 --overwrite
bash slurm/field_forward.slurm
