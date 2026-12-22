#!/bin/bash
# finetune_smoke_cpu.slurm — CPU version of the finetune smoke (notchpeak).
# Same body as finetune_smoke.slurm; header points at civil-np, no GPU.
# >>> confirm account/partition against slurm/eval_alaska.slurm (your working notchpeak CPU header)
#SBATCH --account=civil-np
#SBATCH --partition=civil-np
#SBATCH --time=02:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --job-name=ft_smoke_cpu
#SBATCH --output=slurm/logs/ft_smoke_cpu_%j.out
set -euo pipefail

CFG="${CFG:-configs/finetune/finetune_nse_v3_smoke.yml}"
MODEL="${MODEL:-nse_v3}"
FOLD="${FOLD:-smoke}"

module purge
module load miniconda3/25.9.1
module load cuda/12.1
source activate neuralhydrology
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

echo "=== finetune smoke (CPU): $CFG ==="
python -c "import torch; print('device from config drives placement; cuda avail:', torch.cuda.is_available())"

nh-run finetune --config-file "$CFG"

RUN=$(ls -td runs/finetune_${MODEL}_${FOLD}_* 2>/dev/null | head -1)
if [[ -z "${RUN}" ]]; then
  echo "!! no runs/finetune_${MODEL}_${FOLD}_* dir was created — finetune did not write output"; exit 1
fi
echo "=== finetuned run dir: $RUN ==="
ls -1 "$RUN"/model_epoch*.pt || { echo "!! no checkpoints written"; exit 1; }

nh-run evaluate --run-dir "$RUN" --period test || {
  echo "[watch] evaluate step failed on the finetuned run — inspect before k-fold"; exit 2; }

echo "=== SMOKE PASSED (CPU): finetune + evaluate both completed ==="
echo "run dir: $RUN"
