#!/usr/bin/env python
"""
protocol_facts2.py -- second pass. Fixes the four problems in the first run:
  * Caravan lives under johnsonrc-group1/CARAVAN/, not under the repo
  * v3 lists are named *_v3.txt
  * gauge_area_qc.parquet has duplicate usgs_site_no rows (node_type pairs)
  * passes_qc is in a notebook, not a .py

Run:
    python src/protocol_facts2.py
"""

import glob
import json
import re
import subprocess
from pathlib import Path

import pandas as pd

REPO = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm")
CARAVAN = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN/caravan_unified")
FABRIC = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/alaska_spatial"
              "/nhm_geospatial_fabric/NHM_19.gpkg")
LISTS, QC, SPATIAL = REPO / "data/basin_lists", REPO / "data/qc", REPO / "data/spatial"
OUT = REPO / "data/protocol"
OUT.mkdir(parents=True, exist_ok=True)


def head(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def read_list(p):
    p = Path(p)
    return [ln.strip() for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else None


# ------------------------------------------------- A. every list, glob-discovered
head("A. LIST INVENTORY (glob-discovered)")

found = sorted(glob.glob(str(LISTS / "*.txt")) + glob.glob(str(LISTS / "v3" / "*.txt")))
rows = []
for f in found:
    ids = read_list(f)
    if ids is None:
        continue
    counts = pd.Series([i.split("_")[0] for i in ids]).value_counts().to_dict()
    rows.append({"list": str(Path(f).relative_to(LISTS)), "n": len(ids), **counts})
comp = pd.DataFrame(rows).fillna(0)
if not comp.empty:
    ic = [c for c in comp.columns if c != "list"]
    comp[ic] = comp[ic].astype(int)
    comp.to_csv(OUT / "list_composition_full.csv", index=False)
    print(comp.to_string(index=False))

ft = LISTS / "v3" / "FILTER.txt"
if ft.exists():
    print(f"\n--- v3/FILTER.txt ---\n{ft.read_text()}")

# ------------------------------------------- B. management filter, from the record
head("B. MANAGEMENT FILTER (as recorded by make_lists_v3.py)")

s = QC / "management_filter_v3_summary.csv"
if s.exists():
    d = pd.read_csv(s)
    print(d.to_string(index=False))
else:
    print(f"  (missing) {s}")

f = QC / "management_filter_v3.csv"
if f.exists():
    d = pd.read_csv(f)
    print(f"\nmanagement_filter_v3.csv: {len(d)} rows, columns = {list(d.columns)}")
    for c in ("attrs_missing", "fail_dor", "fail_ire", "keep"):
        if c in d:
            print(f"  {c}: {int(d[c].sum())}")
    if {"attrs_missing", "sub_dataset"} <= set(d.columns):
        print("\n  basins with missing management attributes, by sub-dataset:")
        print(d[d["attrs_missing"]].groupby("sub_dataset").size().to_string())

# ------------------------------------------------------- C. pool QC thresholds
head("C. POOL QC -- find the thresholds")

try:
    g = subprocess.run(
        ["grep", "-rn", "-E", "passes_qc|zero_frac|n_negative|n_valid_train",
         "--include=*.ipynb", "--include=*.py", str(REPO / "notebooks"), str(REPO / "src")],
        capture_output=True, text=True, timeout=120).stdout
    lines = [ln for ln in g.splitlines() if "protocol_facts" not in ln]
    print("\n".join(lines[:60]) or "no hits")
    if len(lines) > 60:
        print(f"... {len(lines) - 60} more")
except Exception as e:
    print(f"grep failed: {e}")

pq = QC / "pool_qc.csv"
if pq.exists():
    d = pd.read_csv(pq)
    print(f"\npool_qc.csv: {len(d)} rows")
    if "subset" in d:
        print(d["subset"].value_counts().to_string())
    # restrict to the pool that was actually trained on
    dl = read_list(LISTS / "donors_train_clean.txt") or read_list(LISTS / "donors_train.txt")
    v3 = read_list(LISTS / "v3" / "donors_train_v3.txt")
    for label, ids in (("donors_train_clean", dl), ("v3 donors_train", v3)):
        if ids and "basin" in d:
            sub = d[d["basin"].isin(ids)]
            print(f"\n  restricted to {label} ({len(sub)} of {len(ids)} matched):")
            for c in ("n_valid_train", "n_valid_val", "zero_frac", "n_negative", "q_std"):
                if c in sub:
                    q = sub[c].describe()
                    print(f"    {c:14s} min {q['min']:.4g}  25% {q['25%']:.4g}  "
                          f"med {q['50%']:.4g}  max {q['max']:.4g}")
            if "q_std" in sub:
                print(f"    q_std == 0: {(sub['q_std'] == 0).sum()}   "
                      f"< 0.05: {(sub['q_std'] < 0.05).sum()}   "
                      f"non-finite: {sub['q_std'].isna().sum()}")

# --------------------------------------------- D. gauge table, deduped this time
head("D. GAUGE TABLE (deduplicated)")

tbl = pd.read_parquet(SPATIAL / "gauge_area_qc.parquet")
tbl["usgs_site_no"] = tbl["usgs_site_no"].astype(str)
print(f"raw rows {len(tbl)}, unique usgs_site_no {tbl['usgs_site_no'].nunique()}")
print("\nnode_type counts:")
print(tbl["node_type"].value_counts().to_string())
dups = tbl[tbl.duplicated("usgs_site_no", keep=False)].sort_values("usgs_site_no")
if len(dups):
    print(f"\nduplicated sites ({dups['usgs_site_no'].nunique()}):")
    print(dups[["usgs_site_no", "node_type", "seg_id", "nhm_area_km2",
                "pct_diff", "eval_exclude"]].to_string(index=False))

# prefer the discharge node when a site is duplicated
order = {"usgs_discharge": 0}
tbl["_rank"] = tbl["node_type"].map(order).fillna(1)
ded = (tbl.sort_values(["usgs_site_no", "_rank"])
          .drop_duplicates("usgs_site_no", keep="first")
          .drop(columns=["_rank"]))
print(f"\ndeduplicated to {len(ded)} gauges")

eval_lists = {
    "maritime_eval": LISTS / "maritime_eval.txt",
    "maritime_eval_v2": LISTS / "maritime_eval_v2.txt",
    "maritime_eval_91": LISTS / "maritime_eval_91.txt",
    "eval_scored": LISTS / "eval_scored.txt",
    "maritime_eval_v3": LISTS / "v3" / "maritime_eval_v3.txt",
}
for name, p in eval_lists.items():
    ids = read_list(p)
    if ids is None:
        print(f"  (missing) {name}")
        continue
    bare = {b.split("_", 1)[1] if "_" in b else b for b in ids}
    ded[f"in_{name}"] = ded["usgs_site_no"].isin(bare)
    n = int(ded[f"in_{name}"].sum())
    print(f"  {name:20s} list {len(ids):3d}  matched {n:3d}  unmatched {len(bare) - n:3d}")
    missing = sorted(bare - set(ded['usgs_site_no']))
    if missing:
        print(f"      not in gauge_area_qc: {missing}")

pbm = REPO / "figures/act1/act1_per_basin_metrics.csv"
if pbm.exists():
    d = pd.read_csv(pbm)
    idc = next((c for c in d.columns if "basin" in c.lower() or "gauge" in c.lower()), d.columns[0])
    d["_site"] = d[idc].astype(str).str.split("_").str[-1]
    keep = ["_site"] + [c for c in ("regime", "n", "n_ow") if c in d.columns]
    ded = ded.merge(d[keep].drop_duplicates("_site"), left_on="usgs_site_no",
                    right_on="_site", how="left").drop(columns=["_site"])

key = "in_maritime_eval_v3" if "in_maritime_eval_v3" in ded else "in_maritime_eval_v2"
if key in ded:
    ev = ded[ded[key]]
    print(f"\nregime counts on {key} (n={len(ev)}):")
    print(ev["regime"].value_counts(dropna=False).to_string() if "regime" in ev
          else "  no regime column")
    if "pct_diff" in ev:
        a = pd.to_numeric(ev["pct_diff"], errors="coerce").abs()
        print(f"\n|pct_diff| on the eval gauges: med {a.median():.2f}%  "
              f">5% {int((a > 5).sum())}  >10% {int((a > 10).sum())}  "
              f">20% {int((a > 20).sum())}  max {a.max():.1f}%")
        worst = ev.reindex(a.sort_values(ascending=False).index).head(10)
        print("\n  ten largest mismatches among eval gauges:")
        print(worst[["usgs_site_no", "station_nm", "nhm_area_km2", "nwis_area_km2",
                     "pct_diff", "area_qc_flag", "eval_exclude"]].to_string(index=False))

ded.to_csv(OUT / "gauge_table_dedup.csv", index=False)
print(f"\n-> data/protocol/gauge_table_dedup.csv ({len(ded)} gauges)")

# --------------------------------------------------------- E. fabric + domain
head("E. FABRIC LAYERS AND DOMAIN DEFINITION")

try:
    print(subprocess.run(["ogrinfo", "-so", str(FABRIC)],
                         capture_output=True, text=True, timeout=300).stdout)
except Exception as e:
    print(f"ogrinfo failed ({e}) -- try: python -c \"import fiona; print(fiona.listlayers('{FABRIC}'))\"")

spine = pd.read_parquet(SPATIAL / "nhm_upstream_accumulation.parquet")
print(f"spine: {len(spine)} segments")
for c in ("drains_maritime", "terminal"):
    if c in spine:
        print(f"  {c}: {int(spine[c].sum())} True")
if "drains_maritime" in spine:
    print(f"  drains_maritime True == 7434? "
          f"{int(spine['drains_maritime'].sum()) == 7434}")

json.dump({"generated": str(pd.Timestamp.now())},
          open(OUT / "protocol_facts2.json", "w"), indent=2)
print(f"\nWrote to {OUT}")
