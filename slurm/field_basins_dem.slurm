#!/bin/bash
#SBATCH -A civil-np -p civil-np --qos=civil-np -n 1 -c 4 --mem=48G -t 4:00:00 -J field_dem -o slurm/logs/%x_%j.out
# DEM basins for the sites the fabric cannot resolve, then the combined basin table.
set -eo pipefail
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
PY=$HOME/.conda/envs/neuralhydrology/bin/python
# own small environment on top of neuralhydrology, so the training environment is not touched
[ -x envs/dem/bin/python ] || $PY -m venv --system-site-packages envs/dem
envs/dem/bin/python -c "import pyflwdir, rasterio" 2>/dev/null || envs/dem/bin/python -m pip install -q pyflwdir rasterio
$PY src/field_basins.py > /dev/null
envs/dem/bin/python src/field_dem_basins.py
$PY src/field_basins.py
