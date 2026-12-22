#!/bin/bash
#SBATCH -A civil-np -p civil-np --qos=civil-np -n 1 -c 8 --mem=64G -t 4:00:00 -J field_inputs -o slurm/logs/%x_%j.out
# Field sites: ERA5-Land forcing + HydroATLAS statics for data/field2026/field_basins.gpkg. Writes only akfield files.
set -eo pipefail
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
$HOME/.conda/envs/neuralhydrology/bin/python src/field_inputs.py --check-n 20 $FIELD_ARGS
