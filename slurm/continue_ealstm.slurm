#!/bin/bash
#SBATCH --job-name=cont_ealstm_lb730
#SBATCH --account=rai
#SBATCH --partition=rai-gpu-grn
#SBATCH --qos=rai-gpu-grn
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=196G
#SBATCH --gres=gpu:1
#SBATCH --time=7-00:00:00
#SBATCH --exclude=grn026
#SBATCH --output=slurm/logs/%x_%j.out

set -euo pipefail

module purge
module load miniconda3/25.9.1
module load cuda/12.1

# conda hook BEFORE activate (the 55-byte-log failure mode)
eval "$(conda shell.bash hook)"
conda activate neuralhydrology

# granite node images ship an older system libstdc++ than the env was built
# against -> GLIBCXX_3.4.29 ImportError without this
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

RUN_DIR="runs/bench_c2_ealstm_lb730_1109_185207"

# guard: never let an unset/garbage RUN_DIR through (convention 19)
case "$RUN_DIR" in
  runs/_*|"") echo "bad RUN_DIR: '$RUN_DIR'" >&2; exit 1 ;;
esac
[[ -d "$RUN_DIR" ]] || { echo "RUN_DIR does not exist: $RUN_DIR" >&2; exit 1; }

echo "=== resuming from: ==="
ls -1 "$RUN_DIR"/model_epoch*.pt | tail -1

nh-run continue_training --run-dir "$RUN_DIR"

echo "=== training returned $? ; checkpoints now: ==="
ls -1 "$RUN_DIR"/model_epoch*.pt | tail -3
