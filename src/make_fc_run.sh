#!/bin/bash
# make_fc_run.sh — v12 §6.6: forcing climatology as static attributes.
#
# Derives one training config from the backbone (h1024 / wd1e-5 / NSE loss) by
# appending the fc_* features to static_attributes and nothing else, so the
# comparison against the backbone is a single change. Then derives the slurm
# from the script that produced the existing bench runs.
#
# Run make_forcing_clim_attrs.py FIRST -- this reads the feature names from the
# attribute file it wrote.

set -euo pipefail

BASE_CFG="configs/bench/bench_cudalstm_h1024_wd1e5_nse_v3.yml"   # <-- confirm
NEW_CFG="configs/bench/bench_fcstatics_h1024_wd1e5_nse_v3.yml"
NEW_NAME="bench_fcstatics_h1024_wd1e5_nse_v3"
ATTR_FILE=$(ls /uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN/caravan_unified/attributes/ak_maritime/attributes_forcingclim_*.csv 2>/dev/null | head -1)
SRC_SLURM="slurm/bench_array_v2.slurm"
DST_SLURM="slurm/fc_statics.slurm"

if [[ ! -f "$BASE_CFG" ]]; then
  echo "FATAL: $BASE_CFG not found. Find the backbone config with:"
  echo "  ls configs/bench/ | grep h1024_wd1e5"
  exit 1
fi
if [[ -z "${ATTR_FILE:-}" || ! -f "$ATTR_FILE" ]]; then
  echo "FATAL: no attributes_forcingclim_*.csv -- run make_forcing_clim_attrs.py first"
  exit 1
fi

FEATS=$(head -1 "$ATTR_FILE" | tr ',' '\n' | grep '^fc_' || true)
[[ -n "$FEATS" ]] || { echo "FATAL: no fc_* columns in $ATTR_FILE"; exit 1; }
echo "features to add:"; echo "$FEATS" | sed 's/^/  /'

echo
echo "=== current static_attributes in $BASE_CFG"
awk '/^static_attributes:/{f=1} f{print} f&&/^[a-z_]+:/&&!/^static_attributes:/{exit}' \
  "$BASE_CFG" | head -40

cp "$BASE_CFG" "$NEW_CFG"

# Append the new features to the end of the static_attributes block.
python - "$NEW_CFG" "$NEW_NAME" <<PY
import sys, re
path, name = sys.argv[1], sys.argv[2]
feats = """$FEATS""".split()
lines = open(path).read().split('\n')
out, i, done = [], 0, False
while i < len(lines):
    line = lines[i]
    out.append(line)
    if line.startswith('static_attributes:') and not done:
        i += 1
        indent = '  '
        while i < len(lines) and (lines[i].startswith((' ', '\t', '-')) or not lines[i].strip()):
            if lines[i].strip().startswith('-'):
                indent = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
            out.append(lines[i]); i += 1
        for f in feats:
            out.append(f'{indent}- {f}')
        done = True
        continue
    i += 1
if not done:
    sys.exit('FATAL: no static_attributes block found')
txt = '\n'.join(out)
txt = re.sub(r'^experiment_name:.*$', f'experiment_name: {name}', txt, flags=re.M)
open(path, 'w').write(txt)
print(f'added {len(feats)} features, set experiment_name: {name}')
PY

echo
echo "=== diff"
diff "$BASE_CFG" "$NEW_CFG" || true

echo
echo "=== deriving slurm from $SRC_SLURM"
if [[ -f "$SRC_SLURM" ]]; then
  sed -e "s/^#SBATCH --job-name=.*/#SBATCH --job-name=ak_fcstat/" \
      -e "s/^#SBATCH --array=.*/#SBATCH --array=1-1/" \
      "$SRC_SLURM" > "$DST_SLURM"
  diff "$SRC_SLURM" "$DST_SLURM" || true
  echo
  echo "The bench array reads a manifest. Point it at a one-line manifest:"
  echo "  printf '%s 1e-5\\n' $NEW_CFG > configs/fc_manifest.txt"
  echo "  # then edit $DST_SLURM to read configs/fc_manifest.txt"
  echo "  sbatch $DST_SLURM"
else
  echo "  $SRC_SLURM not found -- list options with: ls slurm/*.slurm"
fi
