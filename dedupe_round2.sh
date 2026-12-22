#!/bin/bash
# dedupe_round2.sh — the round-2 array was submitted twice, so each successful
# Tier A strategy has two completed run dirs. Keep the NEWEST dir that actually
# holds a model_epoch020.pt, archive the rest. Skips singletons and never keeps
# a stub. Run from the repo root. Idempotent — safe to re-run.
set -euo pipefail

ARCHIVE=runs/_archive_round2_dupes
mkdir -p "$ARCHIVE"

# every strategy/ablation base name we might have duplicates of
BASES="strat_R_rain strat_R_snow strat_R_melt strat_S9_oracle_signature \
strat_R_rand_n7806_for_rain strat_R_rand_n4029_for_snow strat_R_rand_n1352_for_melt \
abl_seq2seq_pln30 abl_seq2seq_pln90 abl_seq2seq_pln365 abl_statics_embed"

for base in $BASES; do
  # newest-first list of matching dirs
  dirs=$(ls -dt runs/${base}_* 2>/dev/null || true)
  n=$(printf '%s\n' "$dirs" | grep -c . || true)

  if [ "$n" -lt 2 ]; then
    echo "  $base: $n dir(s) — nothing to dedupe"
    continue
  fi

  keep=$(printf '%s\n' "$dirs" | head -1)
  if ! ls "$keep"/model_epoch020.pt >/dev/null 2>&1; then
    echo "  !! $base: newest ($(basename "$keep")) has NO epoch-20 checkpoint — SKIPPING, inspect by hand"
    continue
  fi

  echo "  $base: keep $(basename "$keep")"
  printf '%s\n' "$dirs" | tail -n +2 | while read -r d; do
    [ -z "$d" ] && continue
    echo "      archive $(basename "$d")"
    mv "$d" "$ARCHIVE"/
  done
done

echo
echo "=== after dedupe: each strategy/ablation should show exactly ONE dir ==="
ls -d runs/strat_* runs/abl_* 2>/dev/null
