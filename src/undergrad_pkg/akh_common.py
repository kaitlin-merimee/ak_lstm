"""Shared paths + helpers for the undergrad hand-off package scripts.
Override any location with environment variables (AKH_GROUP, AKH_REPO, AKH_OUT, AKH_FABRIC, ...)."""
import os, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

GROUP = Path(os.environ.get("AKH_GROUP", "/uufs/chpc.utah.edu/common/home/johnsonrc-group2"))
REPO = Path(os.environ.get("AKH_REPO", str(GROUP / "Meyer" / "ak_lstm")))
OUT = Path(os.environ.get("AKH_OUT", str(REPO / "data" / "handoff_undergrad")))
OUT.mkdir(parents=True, exist_ok=True)

def first_existing(*cands, label="file", env=None, required=True):
    if env and os.environ.get(env):
        cands = (os.environ[env],) + tuple(cands)
    for c in cands:
        if c and Path(c).exists():
            return Path(c)
    if required:
        sys.exit(f"[ERROR] could not find {label}. Tried:\n  " + "\n  ".join(str(c) for c in cands) +
                 (f"\nSet env var {env}=/full/path to point at it." if env else ""))
    return None

def P():
    """Resolve all input paths once."""
    sp = REPO / "data" / "spatial"
    asp = [GROUP / "alaska_spatial", GROUP / "Meyer" / "alaska_spatial", sp]
    def a(*names):  # candidates inside each alaska_spatial-like dir
        return [d.joinpath(*names) for d in asp]
    return dict(
        assign=first_existing(REPO / "data/protocol/basin_assignments_v3b.csv", label="basin_assignments_v3b.csv", env="AKH_ASSIGN"),
        area_qc=first_existing(sp / "gauge_area_qc.parquet", label="gauge_area_qc.parquet", env="AKH_AREAQC"),
        spine=first_existing(sp / "nhm_upstream_accumulation.parquet", label="nhm_upstream_accumulation.parquet", env="AKH_SPINE"),
        core_cats=first_existing(sp / "core_domain_catchments.gpkg", label="core_domain_catchments.gpkg", env="AKH_CORECATS"),
        inv=first_existing(sp / "gauge_inventory_combined.gpkg", label="gauge_inventory_combined.gpkg", env="AKH_INV", required=False),
        interior=first_existing(sp / "interior_donor_inventory.parquet", label="interior_donor_inventory.parquet", env="AKH_INTERIOR", required=False),
        fabric=first_existing(*a("nhm_geospatial_fabric", "NHM_19.gpkg"), label="NHM_19.gpkg", env="AKH_FABRIC", required=False),
        atlas=first_existing(*a("BasinATLAS_v10_lev12_AK.gpkg"), label="BasinATLAS_v10_lev12_AK.gpkg", env="AKH_ATLAS", required=False),
        por_csv=first_existing(*a("usgs_gages_period_of_record.csv"), label="usgs_gages_period_of_record.csv", env="AKH_PORCSV", required=False),
    )

def find_caravan_attr_files(kind="hydroatlas"):
    """Locate attributes_<kind>_ak*.csv. Dataset keys are normalised (ak_igage / akigage -> 'akigage')."""
    roots = [os.environ.get("AKH_CARAVAN")] if os.environ.get("AKH_CARAVAN") else []
    roots += [GROUP / "CARAVAN" / "caravan_unified", REPO / "data" / "caravan_unified", REPO / "caravan_unified",
              GROUP / "Meyer" / "caravan_unified", GROUP / "caravan_unified"]
    for r in roots:
        if r and Path(r).exists() and list(Path(r).glob(f"attributes/*/attributes_{kind}_*.csv")):
            files = list(Path(r).glob(f"attributes/*/attributes_{kind}_*.csv")); break
    else:
        return {}
    keep = {}
    for f in sorted(files):                       # prefer the underscore-free directory name (akmaritime over ak_maritime)
        ds = f.parent.name
        if not ds.lower().startswith("ak"): continue
        key = ds.replace("_", "").lower()
        if key not in keep or "_" not in ds:
            keep[key] = f
    return keep

def norm_site(x):
    """'akmaritime_15008000' / 15008000.0 / '15008000' -> '15008000' (8-15 trailing digits) else NaN."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    m = re.search(r"(\d{8,15})(?:\.0)?$", str(x).strip())
    return m.group(1) if m else np.nan

def pick(df, cands, label, required=True):
    low = {c.lower(): c for c in df.columns}
    for c in cands:
        if c.lower() in low:
            return low[c.lower()]
    if required:
        sys.exit(f"[ERROR] no column for '{label}' among {list(cands)}.\nColumns present: {list(df.columns)}\n"
                 f"Run 00_inspect_inputs.py and tell Claude the right name.")
    return None

def read_csv_ids(path, id_cands=("usgs_site_no", "site_no", "gauge_id", "basin_id", "site_id", "usgs_id")):
    hdr = pd.read_csv(path, nrows=0).columns
    idc = [c for c in hdr if c.lower() in id_cands]
    return pd.read_csv(path, dtype={c: str for c in idc})

def best_id_col(gdf, ids, min_frac=0.5, by="ids"):
    """Pick the numeric column whose values overlap `ids` the most (handles unknown id-column names)."""
    ids = set(int(i) for i in ids)
    best, bestn = None, 0
    for c in gdf.columns:
        if c == "geometry":
            continue
        v = pd.to_numeric(gdf[c], errors="coerce").dropna()
        if v.empty:
            continue
        n = int(v.astype("int64").isin(ids).sum())
        if n > bestn:
            best, bestn = c, n
    denom = min(len(ids), len(gdf))
    if best is None or bestn < min_frac * denom:
        sys.exit(f"[ERROR] could not identify the segment-id column (best={best}, overlap={bestn}/{denom}).")
    return best

def union(geoseries):
    return geoseries.union_all() if hasattr(geoseries, "union_all") else geoseries.unary_union

def to_str_dates(df):
    for c in df.columns:
        if str(df[c].dtype).startswith("datetime"):
            df[c] = df[c].dt.strftime("%Y-%m-%d")
    return df
