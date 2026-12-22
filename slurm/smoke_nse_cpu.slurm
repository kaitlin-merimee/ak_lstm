#!/bin/bash
#SBATCH --job-name=smoke_nse_cpu
#SBATCH --output=logs/smoke_nse_cpu_%j.out
#SBATCH --account=civil-np
#SBATCH --partition=civil-np
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00

set -euo pipefail
module load miniconda3/25.9.1
conda activate neuralhydrology
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
nh-run train --config-file configs/smoke_nse_cpu.yml