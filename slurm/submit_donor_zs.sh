#!/bin/bash
# List finished donor v4 runs (model_epoch020.pt) that have no zero-shot score yet, then submit
# one CPU task per run. Login-safe (ls + sbatch). Rerun as more donor runs finish, but only after
# the previous batch has finished (runs still being scored would be listed again).
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm || exit 1
LIST=configs/donor_v4/zs_batch_$(date +%m%d_%H%M).txt
: > "$LIST"
for d in runs/donorv4_*/; do
  r=$(basename "$d")
  [[ $r == *SMOKE* ]] && continue
  [ -f "${d}model_epoch020.pt" ] || continue
  [ -f "results/donor_v4_zs/${r}.csv" ] && continue
  echo "$r" >> "$LIST"
done
N=$(wc -l < "$LIST")
echo "$N finished, unscored donor runs -> $LIST"
cat "$LIST"
[ "$N" -gt 0 ] || exit 0
sbatch --export=ALL,LIST="$LIST" --array=1-"$N"%6 slurm/donor_zs_array.slurm
