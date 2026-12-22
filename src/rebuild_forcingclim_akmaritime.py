#!/usr/bin/env python
"""rebuild_forcingclim_akmaritime.py -- forcing-climatology attributes for the
evaluated AK maritime gauges, after rebuild_polygon_forcing.py apply.

Uses features_for() from make_forcing_clim_attrs.py unchanged (same nine
features, same 1981-10-01..2010-09-30 window), but only for the evaluated
gauges in basin_polygon_rule_v1.csv, and MERGES them into the existing
attributes_forcingclim_akmaritime.csv instead of rewriting the file from the
old basin lists (that script rewrites every subdataset from its lists).

  python src/rebuild_forcingclim_akmaritime.py            # dry run: old vs new
  python src/rebuild_forcingclim_akmaritime.py --apply    # backup + merge
Run from the repo root.
"""
import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_forcing_clim_attrs as M  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rule", default="data/protocol/basin_polygon_rule_v1.csv")
ap.add_argument("--apply", action="store_true")
a = ap.parse_args()

rule = pd.read_csv(a.rule, dtype={"site_no": str})
ids = ["akmaritime_" + s for s in rule.loc[rule.status_v1 == "evaluated", "site_no"]]
f = M.ATTR_ROOT / "akmaritime" / f"{M.OUT_PREFIX}_akmaritime.csv"
old = pd.read_csv(f)
cols = old.columns.tolist()
feat = [c for c in cols if c != "gauge_id"]

rows, failed = [], []
for b in ids:
    r, err = M.features_for(b)
    if r is None:
        failed.append((b, err))
    else:
        r["gauge_id"] = b
        rows.append(r)
if failed:
    sys.exit(f"failed: {failed}")
new = pd.DataFrame(rows)[cols]

m = new.merge(old, on="gauge_id", how="left", suffixes=("", "_old"))
print(f"{len(new)} gauges computed; {m[feat[0] + '_old'].isna().sum()} have no current row "
      f"({sorted(m.loc[m[feat[0] + '_old'].isna(), 'gauge_id'])})")
print("median |new - old| per feature:")
print(pd.Series({c: (m[c] - m[c + "_old"]).abs().median() for c in feat}).round(4).to_string())
rebuilt = set("akmaritime_" + rule.loc[rule.inputs_rebuild.astype(str).str.lower() == "true", "site_no"])
same = m[~m.gauge_id.isin(rebuilt) & m[feat[0] + "_old"].notna()]
dmax = max((same[c] - same[c + "_old"]).abs().max() for c in feat) if len(same) else 0
print(f"max |new - old| on the {len(same)} gauges whose forcing did NOT change: {dmax:.2e} (expect ~0)")

if not a.apply:
    print("dry run; --apply to merge")
    sys.exit()
b = f.parent / "_backup_polygon_rule_v1" / f.name
if b.exists():
    sys.exit(f"{b} exists -- already applied")
b.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(f, b)
out = pd.concat([old[~old.gauge_id.isin(new.gauge_id)], new], ignore_index=True)[cols]
tmp = f.with_suffix(".csv.tmp")
out.to_csv(tmp, index=False)
tmp.replace(f)
print(f"wrote {f}: {len(out)} rows (was {len(old)}); backup {b}")
