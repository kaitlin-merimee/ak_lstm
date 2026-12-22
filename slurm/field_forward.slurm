#!/bin/bash
#SBATCH -A civil-np -p civil-np --qos=civil-np -n 1 -c 8 --mem=48G -t 6:00:00 -J field_fwd -o slurm/logs/%x_%j.out
# Forward runs at all field basins, Oct 2024 - Sep 2026: S0 zero-shot (every trained seed) and the five S0 spatial-fold
# fine-tunes. Then the ADCP comparison. Reads the trained runs; writes only results/field2026/.
set -eo pipefail
L=/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
F=/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_field2026/src/run_forward.py
PY=$HOME/.conda/envs/neuralhydrology/bin/python
cd $L; mkdir -p results/field2026
END=${END:-06/09/2026}
go() {  # label epoch rundir
  $PY $F --label "$1" --epoch "$2" --runs "$3" --workdir $L --basins $L/data/field2026/field_basins.txt \
    --start 01/10/2024 --end $END --out $L/results/field2026/$1.parquet
}
for s in 42 43 44; do
  for d in runs/donorv4_fcast_s${s}_S0_global_all_*; do
    if [ -f $d/model_epoch020.pt ]; then go S0_s$s 20 $L/$d; break; fi
  done
done
for k in 1 2 3 4 5; do
  d=$(ls -d runs/finetune_donorv4_fcast_s42_S0_global_all_*_t2_lstm_spatial5_f0${k}_* 2>/dev/null | tail -1)
  if [ -z "$d" ]; then echo "FATAL: no S0 fine-tune for fold $k"; exit 1; fi
  go FT_f0$k 8 $L/$d
done
$PY src/compare_adcp_lstm.py
