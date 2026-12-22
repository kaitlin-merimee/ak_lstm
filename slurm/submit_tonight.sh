#!/bin/bash
# Submits tonight's jobs on notchpeak, in the right order. Run once, from anywhere on notchpeak or granite.
set -eo pipefail
M=/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer
sub() { sbatch -M notchpeak --parsable "$@" | cut -d';' -f1; }
cd $M/ak_field2026; mkdir -p logs
Q=$(sub slurm/12_qrev_run.sh)
cd $M/ak_lstm; mkdir -p slurm/logs
DEP=""; if squeue -M notchpeak -h -u $USER -n field_dem -o %i 2>/dev/null | grep -qE '^[0-9]+'; then
  D=$(squeue -M notchpeak -h -u $USER -n field_dem -o %i | grep -E '^[0-9]+' | head -1); DEP="--dependency=afterany:$D"; echo "waiting for DEM basins $D"; fi
F=$(sub $DEP slurm/field_tonight.slurm)
C=$(sub --dependency=afterok:$F,afterany:$Q -A civil-np -p civil-np --qos=civil-np -n 1 -c 2 --mem=16G -t 0:30:00 -J field_compare \
    -o slurm/logs/%x_%j.out --wrap "cd $M/ak_lstm && $HOME/.conda/envs/neuralhydrology/bin/python src/compare_adcp_lstm.py")
echo "QRev $Q | basins, forcing, model, first plots $F | plots again with QRev values $C"
if [ -d $M/ak_hourly ]; then
  cd $M/ak_hourly; mkdir -p slurm/logs
  S=$(sub slurm/sites_and_basins.slurm); echo "hourly sites and basins $S"
fi
