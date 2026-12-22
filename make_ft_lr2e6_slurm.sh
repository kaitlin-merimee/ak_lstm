#!/bin/bash
# make_ft_lr2e6_slurm.sh — derive slurm/ft_lr2e6_array.slurm from the script
# that produced the existing 337 folds.
#
# Deriving rather than writing from scratch means the partition, account,
# resource lines, module loads and the python invocation are all inherited
# exactly. Only the job name, the manifest path and the array range change.
# Prints a diff at the end -- read it before submitting.

set -euo pipefail

SRC="slurm/finetune_array.slurm"
DST="slurm/ft_lr2e6_array.slurm"
OLD_MANIFEST="configs/ft_array_manifest.txt"
NEW_MANIFEST="configs/ft_lr2e6_array_manifest.txt"

[[ -f "$SRC" ]] || { echo "FATAL: $SRC not found"; exit 1; }
[[ -f "$NEW_MANIFEST" ]] || { echo "FATAL: $NEW_MANIFEST not found -- run gen_ft_lr2e6.sh first"; exit 1; }

N=$(wc -l < "$NEW_MANIFEST")
echo "new arm has $N folds"

echo
echo "=== manifest references in $SRC (these are what get rewritten):"
grep -n 'manifest\|MANIFEST' "$SRC" || echo "(none found -- see the warning below)"

sed -e "s#${OLD_MANIFEST}#${NEW_MANIFEST}#g" \
    -e "s/^#SBATCH --job-name=.*/#SBATCH --job-name=ft_lr2e6/" \
    -e "s/^#SBATCH --array=.*/#SBATCH --array=1-${N}%12/" \
    "$SRC" > "$DST"

# Log paths: if the source hardcodes a job-name-derived log path this is a
# no-op, but if it hardcodes the old name the two arms would interleave logs.
if grep -q 'output=.*finetune' "$DST"; then
  sed -i -e "s#\(#SBATCH --output=\).*#\1slurm/logs/ft_lr2e6_%A_%a.out#" \
         -e "s#\(#SBATCH --error=\).*#\1slurm/logs/ft_lr2e6_%A_%a.out#" "$DST"
fi

chmod --reference="$SRC" "$DST" 2>/dev/null || true

echo
echo "=== diff $SRC -> $DST"
diff "$SRC" "$DST" || true

echo
echo "=== checks"
if ! grep -q "$NEW_MANIFEST" "$DST"; then
  echo "WARNING: the new manifest path does not appear in $DST."
  echo "  The source script builds its config list some other way -- open it and"
  echo "  point it at $NEW_MANIFEST by hand before submitting."
fi
if grep -q "$OLD_MANIFEST" "$DST"; then
  echo "WARNING: the OLD manifest path still appears in $DST. Fix before submitting."
fi
grep -n '^#SBATCH' "$DST"

echo
echo "next:"
echo "  # smoke test 3 folds first"
echo "  sbatch --array=1-3 $DST"
echo "  # then, once those look right:"
echo "  sbatch $DST"
