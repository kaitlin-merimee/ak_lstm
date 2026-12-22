#!/bin/bash
# gen_ft_lr2e6.sh — build the lr 2e-6 / 8 ep LOO fine-tune arm on statics_embed
#
# Copies the existing lr 1e-5 statics_embed LOO configs and changes exactly two
# lines: the learning rate and experiment_name. Everything else -- base_run_dir,
# epochs, finetune_modules, fold basin lists, date windows -- is inherited
# byte-for-byte, so the two arms differ only in learning rate.
#
# NH writes learning_rate as an epoch-keyed dict:
#     learning_rate:
#       0: 1e-05
# so the value under key 0 is what gets rewritten, not the header line. Scalar
# form is handled too. A schedule with more than one key aborts -- rescaling a
# decay schedule is a judgement call, not a substitution.
#
# Run from the repo root. Writes configs and a manifest. Does not submit.

set -euo pipefail

SRC_DIR="configs/finetune"
SRC_GLOB="*statics_embed_loo*.yml"
DST_DIR="configs/ft_lr2e6"
MANIFEST="configs/ft_lr2e6_array_manifest.txt"
NEW_LR="2e-6"
SUFFIX="_lr2e6"

# Counts learning-rate entries: prints "scalar" or "dict <n>" for one config.
lr_form() {
  awk '
    /^learning_rate:[[:space:]]*[0-9]/ { print "scalar"; found=1; exit }
    /^learning_rate:[[:space:]]*$/     { inblk=1; next }
    inblk && /^[[:space:]]+[0-9]+:[[:space:]]*[0-9.eE+-]+[[:space:]]*$/ { n++; next }
    inblk && /^[^[:space:]#]/          { inblk=0 }
    END { if (!found) print "dict " n+0 }
  ' "$1"
}

echo "=== 1. locate source configs"
mapfile -t SRC < <(find "$SRC_DIR" -maxdepth 1 -name "$SRC_GLOB" | sort)
n_src=${#SRC[@]}
echo "found $n_src configs matching $SRC_DIR/$SRC_GLOB"
[[ "$n_src" -gt 0 ]] || { echo "FATAL: nothing matched"; exit 1; }

echo
echo "=== 2. sample source config"
sed -n '1,20p' "${SRC[0]}"

echo
echo "=== 3. pre-flight on every source config"
fail=0
for f in "${SRC[@]}"; do
  form=$(lr_form "$f")
  case "$form" in
    scalar|"dict 1") ;;
    "dict 0")
      echo "FATAL $f: no learning rate value found"; fail=1; continue ;;
    *)
      echo "FATAL $f: multi-key lr schedule ($form) -- decide how to rescale it:"
      grep -A5 '^learning_rate:' "$f"; fail=1; continue ;;
  esac
  n_name=$(grep -c '^experiment_name:' "$f" || true)
  if [[ "$n_name" -ne 1 ]]; then
    echo "FATAL $f: found $n_name experiment_name lines, expected 1"; fail=1; continue
  fi
  ep=$(awk '/^epochs:/ {print $2}' "$f")
  [[ "$ep" == "8" ]] || echo "WARN  $f: epochs=$ep (expected 8 -- this arm changes lr only)"
done
[[ "$fail" -eq 0 ]] || { echo "aborting, no files written"; exit 1; }
echo "pre-flight ok on all $n_src"
echo "-- lr forms seen:"
for f in "${SRC[@]}"; do lr_form "$f"; done | sort | uniq -c

echo
echo "=== 4. base_run_dir exists"
grep -h '^base_run_dir:' "${SRC[@]}" | awk '{print $2}' | sort -u | while read -r p; do
  [[ -e "$p" ]] && echo "OK      $p" || echo "MISSING $p"
done

echo
echo "=== 5. write configs"
mkdir -p "$DST_DIR"
for f in "${SRC[@]}"; do
  old_name=$(awk '/^experiment_name:/ {print $2}' "$f")
  new_name="${old_name}${SUFFIX}"
  awk -v newlr="$NEW_LR" -v newname="$new_name" '
    /^experiment_name:/ { print "experiment_name: " newname; next }
    /^learning_rate:[[:space:]]*[0-9]/ { print "learning_rate: " newlr; next }
    /^learning_rate:[[:space:]]*$/ { print; inblk=1; next }
    inblk && /^[[:space:]]+[0-9]+:[[:space:]]*[0-9.eE+-]+[[:space:]]*$/ {
      match($0, /^[[:space:]]+/); indent = substr($0, 1, RLENGTH)
      split($0, parts, ":"); key = parts[1]; sub(/^[[:space:]]+/, "", key)
      print indent key ": " newlr; next
    }
    inblk && /^[^[:space:]#]/ { inblk = 0 }
    { print }
  ' "$f" > "$DST_DIR/${new_name}.yml"
done
n_dst=$(find "$DST_DIR" -maxdepth 1 -name '*.yml' | wc -l)
echo "wrote $n_dst configs to $DST_DIR"
[[ "$n_dst" -eq "$n_src" ]] || { echo "FATAL: count mismatch $n_dst != $n_src"; exit 1; }

echo
echo "=== 6. verify"
echo "-- lr values present (expect only ${NEW_LR}, once per config):"
grep -h -A1 '^learning_rate:' "$DST_DIR"/*.yml | grep -v '^learning_rate:\|^--' | sort | uniq -c
echo "-- any surviving 1e-05 anywhere (expect no output):"
grep -l '1e-05\|1e-5' "$DST_DIR"/*.yml || true
echo "-- epochs (expect only 8):"
grep -h '^epochs:' "$DST_DIR"/*.yml | sort | uniq -c
echo "-- duplicate experiment_name (expect no output):"
grep -h '^experiment_name:' "$DST_DIR"/*.yml | awk '{print $2}' | sort | uniq -d
echo "-- diff of one pair (expect exactly 2 changed lines):"
diff "${SRC[0]}" "$DST_DIR/$(awk '/^experiment_name:/ {print $2}' "${SRC[0]}")${SUFFIX}.yml" || true
echo "-- collision with existing run dirs (expect no output):"
for n in $(grep -h '^experiment_name:' "$DST_DIR"/*.yml | awk '{print $2}'); do
  compgen -G "runs/${n}_*" >/dev/null && echo "COLLISION: runs/${n}_*"
done
echo "-- YAML parses (expect no output):"
python - "$DST_DIR" <<'PY'
import sys, glob, yaml
bad = 0
for p in sorted(glob.glob(sys.argv[1] + "/*.yml")):
    try:
        c = yaml.safe_load(open(p))
        lr = c.get("learning_rate")
        v = list(lr.values())[0] if isinstance(lr, dict) else lr
        if float(v) != 2e-6:
            print(f"BAD LR {p}: {lr}"); bad += 1
    except Exception as e:
        print(f"PARSE FAIL {p}: {e}"); bad += 1
sys.exit(1 if bad else 0)
PY

echo
echo "=== 7. manifest"
find "$DST_DIR" -maxdepth 1 -name '*.yml' | sort > "$MANIFEST"
echo "$MANIFEST: $(wc -l < "$MANIFEST") lines"
echo "-- existing manifest format, for comparison:"
head -2 configs/ft_array_manifest.txt 2>/dev/null || echo "(not found)"
echo "-- new manifest, first 2 lines:"
head -2 "$MANIFEST"
echo "-- field count per line (every line must print the same number):"
awk 'NF && $1 !~ /^#/ {print NF}' "$MANIFEST" | sort | uniq -c
echo "-- stat every path (expect no MISSING):"
while read -r p; do [[ -f "$p" ]] || echo "MISSING: $p"; done < "$MANIFEST"

echo
echo "done. next: bash make_ft_lr2e6_slurm.sh"
