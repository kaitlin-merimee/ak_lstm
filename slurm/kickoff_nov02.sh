#!/bin/bash
# Nov 2 kickoff. Login-safe (grep/sed on one script + sbatch). Run from notchpeak:
#   bash slurm/kickoff_nov02.sh
set -e
cd /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
for f in slurm/score_nov02.sh slurm/donor_zs_array.slurm slurm/submit_donor_zs.sh slurm/score_gate_v4.sh; do
  [ -f "$f" ] || { echo "missing $f"; exit 1; }
done

# 1. add nosoil T2 to the gate scoring LIST (the Oct 26 rescore only had nosoil t1_head)
if ! grep -qE '^nosoil +abl_c3_nosoil_2709_020634 +t2_lstm' slurm/score_gate_v4.sh; then
  sed -i -E '/^nosoil +abl_c3_nosoil_2709_020634 +t1_head *$/a nosoil          abl_c3_nosoil_2709_020634                          t2_lstm' slurm/score_gate_v4.sh
fi
echo "--- nosoil lines in score_gate_v4.sh:"; grep -nE '^nosoil' slurm/score_gate_v4.sh
grep -qE '^nosoil +abl_c3_nosoil_2709_020634 +t2_lstm' slurm/score_gate_v4.sh || { echo "edit failed"; exit 1; }

# 2. gate + joint + ceiling scoring (one CPU job)
echo "--- scoring job:"; sbatch slurm/score_nov02.sh

# 3. zero-shot scoring of finished donor runs (one CPU task per run)
echo "--- donor zero-shot:"; bash slurm/submit_donor_zs.sh
