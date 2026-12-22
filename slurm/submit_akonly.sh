#!/bin/bash
# Rebuild the Alaska-only configs, then a one-run test; the other 34 start only if it finishes.
set -eo pipefail
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
$HOME/.conda/envs/neuralhydrology/bin/python src/make_akonly_v4.py --write
scancel -M granite -u $USER 2918644 || true        # the 34 that were waiting on the failed test
N=$(wc -l < configs/akonly_v4/manifest.txt)
A=$(sbatch -M granite --parsable --time=12:00:00 --mem=64G --export=ALL,MANIFEST=configs/akonly_v4/manifest.txt --array=1 slurm/donor_v4_array.slurm | cut -d';' -f1)
B=$(sbatch -M granite --parsable --time=12:00:00 --mem=64G --export=ALL,MANIFEST=configs/akonly_v4/manifest.txt --array=2-$N%8 --dependency=afterok:$A slurm/donor_v4_array.slurm | cut -d';' -f1)
echo "test $A | other $((N - 1)) runs $B"
