#!/bin/bash
# repoint_caravan_links.sh -- swap johnsonrc-group1 -> johnsonrc-group2 in every symlink under
# caravan_unified/{attributes,timeseries/csv,timeseries/netcdf}. Refuses to touch a link whose
# group2 target does not exist. Usage: bash slurm/repoint_caravan_links.sh [--apply]
D=/uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN/caravan_unified
APPLY=0; [ "$1" == "--apply" ] && APPLY=1
fail=0
for dir in "$D/attributes" "$D/timeseries/csv" "$D/timeseries/netcdf"; do
  for link in "$dir"/*; do
    [ -L "$link" ] || continue
    old=$(readlink "$link")
    case "$old" in *johnsonrc-group1*) ;; *) echo "skip (not group1): $link -> $old"; continue;; esac
    new=${old/johnsonrc-group1/johnsonrc-group2}
    if [ ! -d "$new" ]; then echo "MISSING TARGET: $link -> $new"; fail=1; continue; fi
    n=$(ls "$new" | head -2000 | wc -l)
    if [ "$APPLY" == "1" ]; then
      ln -sfn "$new" "$link" && echo "repointed: $link -> $new  ($n+ entries)"
    else
      echo "would repoint: $link -> $new  ($n+ entries)"
    fi
  done
done
[ "$fail" == "1" ] && echo "!! some targets missing on group2 -- fix those before --apply" && exit 1
echo "done (apply=$APPLY)"
