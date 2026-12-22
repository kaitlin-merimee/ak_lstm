#!/bin/bash
# make_fc_run.sh — v12 §6.6: forcing climatology as static attributes.
#
# Builds TWO configs, one per base, each differing from its parent only by the
# nine fc_* features appended to static_attributes:
#
#   bench_cudalstm_h1024_wd1e5_nse_v3   plain backbone, no statics embedding.
#       beta_ow 1.455, and the only config with four seed replicates, so the
#       0.393 noise floor applies directly.
#   abl_statics_embed                   statics passed through an embedding.
#       beta_ow 1.212 -- the embedding already moved volume bias the way §4.3
#       predicts, so this tests whether the embedding is what delivers static
#       information to the model.
#
# The contrast between the two is the point; either alone is weaker.
#
# Assumes the fc_* attribute files exist (make_forcing_clim_attrs.py) and the
# swe_mean_f sentinel has been NaN'd.

set -euo pipefail

REPO=/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm
cd "$REPO"

CARAVAN=/uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN/caravan_unified
ATTR_FILE="$CARAVAN/attributes/akmaritime/attributes_forcingclim_akmaritime.csv"
MANIFEST="configs/fc_manifest.txt"
SRC_SLURM="slurm/bench_array_v2.slurm"
DST_SLURM="slurm/fc_statics.slurm"
WD="1e-5"

# base-config search pattern  ->  new experiment_name
declare -A BASES=(
  ["*h1024_wd1e5_nse_v3*.yml"]="bench_fcstatics_h1024_wd1e5_nse_v3"
  ["*statics_embed*.yml"]="abl_fcstatics_embed"
)

[[ -f "$ATTR_FILE" ]] || { echo "FATAL: $ATTR_FILE missing"; exit 1; }
FEATS=$(head -1 "$ATTR_FILE" | tr ',' '\n' | grep '_f$' | grep -v gauge_id || true)
[[ -n "$FEATS" ]] || { echo "FATAL: no _f columns in $ATTR_FILE"; head -1 "$ATTR_FILE"; exit 1; }
echo "features ($(echo "$FEATS" | wc -l)):"; echo "$FEATS" | sed 's/^/  /'

# sentinel check -- must already be handled
if python -c "
import pandas as pd,glob,sys
A='$CARAVAN/attributes'
n=sum(int((pd.read_csv(f)['swe_mean_f']==10000).sum())
      for f in glob.glob(f'{A}/*/attributes_forcingclim_*.csv'))
sys.exit(1 if n else 0)"; then
  echo "sentinel check: clean"
else
  echo "FATAL: swe_mean_f == 10000 still present -- run the sentinel fix first"; exit 1
fi

: > "$MANIFEST"

for pat in "${!BASES[@]}"; do
  NEW_NAME="${BASES[$pat]}"
  BASE_CFG=$(find configs -name "$pat" ! -name '*_s4*' ! -name '*fcstatics*' \
             ! -path '*/finetune/*' ! -path '*/ft_*' | head -1)
  if [[ -z "${BASE_CFG:-}" || ! -f "$BASE_CFG" ]]; then
    echo "SKIP $NEW_NAME: no config matched $pat"; continue
  fi
  NEW_CFG="$(dirname "$BASE_CFG")/${NEW_NAME}.yml"

  echo
  echo "================ $NEW_NAME"
  echo "base: $BASE_CFG"
  echo -n "  base static_attributes: "
  awk '/^static_attributes:/{f=1;next} f&&/^[a-zA-Z_]+:/{exit} f&&/^[[:space:]]*-/{n++} END{print n+0}' "$BASE_CFG"

  python - "$BASE_CFG" "$NEW_CFG" "$NEW_NAME" <<PY
import sys, re
src, dst, name = sys.argv[1], sys.argv[2], sys.argv[3]
feats = """$FEATS""".split()
lines = open(src).read().split('\n')
out, i, done = [], 0, False
while i < len(lines):
    out.append(lines[i])
    if lines[i].startswith('static_attributes:') and not done:
        i += 1
        indent = '  '
        while i < len(lines) and (not lines[i].strip()
                          or re.match(r'^\s', lines[i])
                          or lines[i].lstrip().startswith('-')):
            if lines[i].strip().startswith('-'):
                indent = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
            out.append(lines[i]); i += 1
        for f in feats:
            out.append(f'{indent}- {f}')
        done = True
        continue
    i += 1
if not done:
    sys.exit('FATAL: no static_attributes block')
txt = '\n'.join(out)
txt = re.sub(r'^experiment_name:.*\$', f'experiment_name: {name}', txt, flags=re.M)
open(dst, 'w').write(txt)
print(f'  wrote {dst}')
PY

  echo "  --- diff (expect only added features + experiment_name)"
  diff "$BASE_CFG" "$NEW_CFG" | sed 's/^/    /' || true

  python - <<PY
import yaml
c = yaml.safe_load(open('$NEW_CFG'))
sa = c.get('static_attributes', [])
feats = """$FEATS""".split()
missing = [f for f in feats if f not in sa]
print(f'  parses OK; static_attributes={len(sa)}; missing={missing or "none"}')
print(f'  name={c.get("experiment_name")} hidden={c.get("hidden_size")} '
      f'loss={c.get("loss")} epochs={c.get("epochs")} seq={c.get("seq_length")}')
emb = c.get('statics_embedding')
print(f'  statics_embedding: {emb}')
PY

  printf '%s %s\n' "$NEW_CFG" "$WD" >> "$MANIFEST"
done

N=$(wc -l < "$MANIFEST")
echo
echo "=== manifest ($N lines)"; cat "$MANIFEST"
echo "existing manifest format for comparison:"
head -2 configs/lookback_manifest.txt 2>/dev/null || echo "  (none found)"
[[ "$N" -ge 1 ]] || { echo "FATAL: empty manifest"; exit 1; }

echo
echo "=== slurm"
[[ -f "$SRC_SLURM" ]] || { echo "FATAL: $SRC_SLURM not found"; ls slurm/*.slurm; exit 1; }
sed -e "s/^#SBATCH --job-name=.*/#SBATCH --job-name=ak_fcstat/" \
    -e "s/^#SBATCH --array=.*/#SBATCH --array=1-${N}/" \
    -e "s/^#SBATCH --account=.*/#SBATCH --account=rai/" \
    -e "s/^#SBATCH --partition=.*/#SBATCH --partition=rai-gpu-grn/" \
    -e "s/^#SBATCH --qos=.*/#SBATCH --qos=rai-gpu-grn/" \
    -e "s#configs/[A-Za-z0-9_]*manifest\.txt#${MANIFEST}#g" \
    "$SRC_SLURM" > "$DST_SLURM"

grep -q '^#SBATCH --qos=' "$DST_SLURM" || \
  sed -i "/^#SBATCH --partition=/a #SBATCH --qos=rai-gpu-grn" "$DST_SLURM"
chmod --reference="$SRC_SLURM" "$DST_SLURM" 2>/dev/null || true

diff "$SRC_SLURM" "$DST_SLURM" || true
echo; grep -n '^#SBATCH' "$DST_SLURM"

echo
if grep -q "$MANIFEST" "$DST_SLURM"; then
  echo "manifest wired OK"
else
  echo "WARNING: $MANIFEST not referenced in $DST_SLURM."
  echo "  The source builds its config list another way -- point it at"
  echo "  $MANIFEST by hand, or the job will retrain the ORIGINAL configs"
  echo "  and complete normally, which is the hardest failure to notice."
fi

echo
echo "then:  sbatch $DST_SLURM"
