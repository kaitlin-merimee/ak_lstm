#!/usr/bin/env python
"""
protocol_facts.py -- pull the exact numbers and ID lists needed for the
common experimental protocol document.

Run from anywhere on CHPC:

    conda activate <your nh env>
    python protocol_facts.py --repo /uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm

Writes everything to <repo>/data/protocol/ and prints a compact summary.
Nothing is modified; this is read-only.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

# ----------------------------------------------------------------------------- setup
ap = argparse.ArgumentParser()
ap.add_argument(
    "--repo",
    default="/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm",
)
ap.add_argument("--caravan", default=None, help="caravan_unified dir if not <repo>/data/caravan_unified")
args = ap.parse_args()

REPO = Path(args.repo)
LISTS = REPO / "data" / "basin_lists"
QC = REPO / "data" / "qc"
SPATIAL = REPO / "data" / "spatial"
OUT = REPO / "data" / "protocol"
OUT.mkdir(parents=True, exist_ok=True)

report = {}


def head(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def read_list(path):
    p = Path(path)
    if not p.exists():
        return None
    return [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]


def prefix(bid):
    """Caravan sub-dataset prefix: everything before the first underscore."""
    return bid.split("_")[0]


# ----------------------------------------------------------------- A. sub-datasets
head("A. CARAVAN SUB-DATASETS")

CARAVAN = Path(args.caravan) if args.caravan else None
if CARAVAN is None:
    for cand in [REPO / "data" / "caravan_unified", REPO / "caravan_unified",
                 REPO.parent / "caravan_unified"]:
        if cand.exists():
            CARAVAN = cand
            break

sub_dirs = []
if CARAVAN and (CARAVAN / "attributes").exists():
    sub_dirs = sorted(d.name for d in (CARAVAN / "attributes").iterdir() if d.is_dir())
    print(f"caravan_unified = {CARAVAN}")
    print(f"attribute sub-dataset dirs ({len(sub_dirs)}):")
    for s in sub_dirs:
        print(f"  {s}")
else:
    print("!! caravan_unified/attributes not found -- pass --caravan explicitly")

report["caravan_dir"] = str(CARAVAN) if CARAVAN else None
report["subdataset_dirs"] = sub_dirs

# basin counts per sub-dataset in each list, current generation first
list_files = {
    "v3_donors_train": LISTS / "v3" / "donors_train.txt",
    "v3_donors_val": LISTS / "v3" / "donors_val.txt",
    "v3_donors_train_fc": LISTS / "v3" / "donors_train_fc.txt",
    "v3_donors_val_fc": LISTS / "v3" / "donors_val_fc.txt",
    "v3_maritime_eval": LISTS / "v3" / "maritime_eval.txt",
    "donors_train": LISTS / "donors_train.txt",
    "donors_val": LISTS / "donors_val.txt",
    "maritime_eval": LISTS / "maritime_eval.txt",
    "maritime_eval_v2": LISTS / "maritime_eval_v2.txt",
    "maritime_eval_91": LISTS / "maritime_eval_91.txt",
    "eval_scored": LISTS / "eval_scored.txt",
    "alaska_natural_96": LISTS / "alaska_natural_96.txt",
    "leakage_excluded": LISTS / "leakage_excluded.txt",
}

rows = []
for name, path in list_files.items():
    ids = read_list(path)
    if ids is None:
        print(f"  (missing) {name}: {path}")
        continue
    counts = Counter(prefix(b) for b in ids)
    rows.append({"list": name, "n": len(ids), **counts})

comp = pd.DataFrame(rows).fillna(0)
if not comp.empty:
    intcols = [c for c in comp.columns if c not in ("list",)]
    comp[intcols] = comp[intcols].astype(int)
    comp.to_csv(OUT / "list_composition.csv", index=False)
    print("\nBasins per sub-dataset per list -> data/protocol/list_composition.csv")
    print(comp.to_string(index=False))

# ------------------------------------------------------------- B. filter cascade
head("B. FILTER CASCADE (source of truth)")

for script in ["make_lists_v3.py", "make_c3_configs.py"]:
    sp = REPO / "src" / script
    if sp.exists():
        print(f"\n----- src/{script} -----")
        print(sp.read_text())
    else:
        print(f"  (missing) src/{script}")

# ---------------------------------------------------------------- C. QC criteria
head("C. QC CRITERIA")

# find the passes_qc definition wherever it lives
hits = []
for pyf in sorted((REPO / "src").rglob("*.py")) + sorted((REPO / "notebooks").rglob("*.py")):
    try:
        txt = pyf.read_text()
    except Exception:
        continue
    if "passes_qc" in txt:
        hits.append(pyf)
        m = re.search(r"def passes_qc.*?(?=\ndef |\Z)", txt, re.S)
        if m:
            print(f"\n----- {pyf.relative_to(REPO)} -----")
            print(m.group(0))
if not hits:
    print("passes_qc not found under src/ or notebooks/ -- grep the notebooks:")
    print("  grep -rn 'passes_qc' --include='*.ipynb' notebooks/ | head")

pq = QC / "pool_qc.csv"
if pq.exists():
    d = pd.read_csv(pq)
    print(f"\npool_qc.csv: {len(d)} rows, columns = {list(d.columns)}")
    if "q_std" in d:
        print(d["q_std"].describe().to_string())
        print(f"  q_std == 0      : {(d['q_std'] == 0).sum()}")
        print(f"  q_std <  0.05   : {(d['q_std'] < 0.05).sum()}")
        print(f"  q_std non-finite: {(~pd.to_numeric(d['q_std'], errors='coerce').notna()).sum()}")

# management-filter thresholds actually present in the attribute files
if CARAVAN and (CARAVAN / "attributes").exists():
    mgmt = []
    for s in sub_dirs:
        f = list((CARAVAN / "attributes" / s).glob("attributes_hydroatlas_*.csv"))
        if not f:
            continue
        d = pd.read_csv(f[0])
        idcol = d.columns[0]
        mgmt.append({
            "subdataset": s,
            "n": len(d),
            "has_dor_pc_pva": "dor_pc_pva" in d.columns,
            "has_ire_pc_sse": "ire_pc_sse" in d.columns,
            "n_pass_mgmt": int(((d.get("dor_pc_pva", pd.Series(dtype=float)) < 5) &
                                (d.get("ire_pc_sse", pd.Series(dtype=float)) < 2)).sum())
            if {"dor_pc_pva", "ire_pc_sse"} <= set(d.columns) else None,
        })
    if mgmt:
        m = pd.DataFrame(mgmt)
        m.to_csv(OUT / "management_filter_by_subdataset.csv", index=False)
        print("\nManagement filter by sub-dataset -> data/protocol/management_filter_by_subdataset.csv")
        print(m.to_string(index=False))

# ------------------------------------------------------------- D. gauge ID table
head("D. GAUGE / BASIN ID TABLE")

tbl = None
qcf = SPATIAL / "gauge_area_qc.parquet"
if qcf.exists():
    tbl = pd.read_parquet(qcf)
    print(f"gauge_area_qc.parquet: {len(tbl)} rows, columns = {list(tbl.columns)}")
else:
    print(f"  (missing) {qcf}")

if tbl is not None:
    site_col = next((c for c in tbl.columns if "site" in c.lower()), tbl.columns[0])
    tbl[site_col] = tbl[site_col].astype(str)

    # membership flags from each eval list
    def bare(ids):
        return {b.split("_", 1)[1] if "_" in b else b for b in ids}

    for name in ["maritime_eval", "maritime_eval_v2", "maritime_eval_91",
                 "eval_scored", "v3_maritime_eval"]:
        ids = read_list(list_files.get(name, Path("/nonexistent")))
        if ids:
            tbl[f"in_{name}"] = tbl[site_col].isin(bare(ids))

    # regime labels + scored status from the per-basin metrics, if present
    pbm = REPO / "figures" / "act1" / "act1_per_basin_metrics.csv"
    if pbm.exists():
        d = pd.read_csv(pbm)
        idc = next((c for c in d.columns if "basin" in c.lower() or "gauge" in c.lower()), d.columns[0])
        d["_site"] = d[idc].astype(str).str.split("_").str[-1]
        keep = ["_site"] + [c for c in ("regime", "n", "n_ow", "q_obs_mean") if c in d.columns]
        d = d[keep].drop_duplicates("_site")
        tbl = tbl.merge(d, left_on=site_col, right_on="_site", how="left").drop(columns=["_site"])

    tbl.to_csv(OUT / "gauge_table.csv", index=False)
    print(f"-> data/protocol/gauge_table.csv ({len(tbl)} rows)")
    for c in tbl.columns:
        if c.startswith("in_") or c.startswith("eval_exclude") or c.startswith("exclude_"):
            print(f"  {c}: {int(tbl[c].fillna(False).astype(bool).sum())}")
    if "regime" in tbl.columns:
        print("\n  regime counts:")
        print(tbl["regime"].value_counts(dropna=False).to_string())

# ------------------------------------------------------ E. hydrofabric/delineation
head("E. HYDROFABRIC AND DELINEATION")

spine = SPATIAL / "nhm_upstream_accumulation.parquet"
if spine.exists():
    s = pd.read_parquet(spine)
    print(f"nhm_upstream_accumulation.parquet: {len(s)} segments, columns = {list(s.columns)}")
    for c in ("upstream_area_km2", "n_upstream"):
        if c in s.columns:
            print(f"  {c}: {s[c].describe().to_string()}")

core = SPATIAL / "core_domain_catchments.gpkg"
if core.exists():
    try:
        import geopandas as gpd
        g = gpd.read_file(core)
        print(f"\ncore_domain_catchments.gpkg: {len(g)} catchments, crs = {g.crs}, "
              f"columns = {list(g.columns)}")
        if "geometry" in g:
            print(f"  total area (km2, equal-area reproj): "
                  f"{g.to_crs(3338).area.sum() / 1e6:,.0f}")
    except Exception as e:
        print(f"  geopandas read failed: {e}")

if tbl is not None:
    acols = [c for c in tbl.columns if "area" in c.lower() or "pct_diff" in c.lower()]
    if acols:
        print("\nArea cross-walk / QC columns:")
        print(tbl[acols].describe().to_string())
    if "pct_diff" in tbl.columns:
        pd_ = pd.to_numeric(tbl["pct_diff"], errors="coerce").abs()
        for thr in (5, 10, 20):
            print(f"  |pct_diff| > {thr}%: {int((pd_ > thr).sum())}")

# fabric layers
fab = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/alaska_spatial"
           "/nhm_geospatial_fabric/NHM_19.gpkg")
print(f"\nFabric: {fab}")
print("  layer inventory -- run:  ogrinfo -so {}".format(fab))

# --------------------------------------------------------------------- summary
head("SUMMARY")
report["outputs"] = sorted(p.name for p in OUT.iterdir())
(OUT / "protocol_facts.json").write_text(json.dumps(report, indent=2))
print(f"Wrote to {OUT}:")
for p in sorted(OUT.iterdir()):
    print(f"  {p.name}")
print("\nPaste the printed output (or the CSVs) back into the chat to fill in the protocol doc.")
