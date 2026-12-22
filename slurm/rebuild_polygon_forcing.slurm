#!/bin/bash
#SBATCH --job-name=poly_forcing
#SBATCH --account=civil-np
#SBATCH --partition=civil-np
#SBATCH --qos=civil-np
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/%x_%j.out
# Basin polygon rule v1: ERA5-Land forcing for the 24 swapped-in USGS polygons.
# Runs the catchment CHECK first (must pass), then writes
# data/forcing_polygon_v1/polygon_forcing_v1.npz. Changes no CSV.
set -euo pipefail
module purge
module load miniconda3/25.9.1
eval "$(conda shell.bash hook)"
conda activate neuralhydrology
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
python src/rebuild_polygon_forcing.py compute --check-n 20
python src/rebuild_polygon_forcing.py preview
