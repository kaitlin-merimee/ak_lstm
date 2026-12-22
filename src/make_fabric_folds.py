#!/usr/bin/env python
"""
make_fabric_folds.py -- spatial k-fold assignment for the v3b evaluation gauges,
defined entirely on the NHM-19 fabric.

Unit = river system: all gauges whose segment drains to the same terminal
segment (the point the river meets the sea) on the routing spine. Nested
gauges share a terminal, so they can never be split across folds -- by
construction, not by check. No external boundary (HUC) is involved, so the
folds are aligned with the same graph that defines every basin polygon.

Merge rule: river systems are ordered along the coastal arc by gauge-centroid
longitude, then cut into K contiguous groups, choosing the cut that best
balances SCORED gauges (>=365 open-water obs in WY2011-2024), then totals.

TVT flags follow the UCalgary convention: for fold k, k is test,
(k mod K) + 1 is validation, the rest train.

New ungauged sites: pass --extra <csv with columns id,seg_id>. Each is walked
to its terminal and reported with its river system and fold (or "none" if its
river system holds no evaluation gauge -- then every fold model is
out-of-sample for it).

    python src/make_fabric_folds.py
    python src/make_fabric_folds.py --extra data/sites/new_sites.csv
Writes data/qc/spatial_folds_v3b.csv  (+ data/qc/extra_site_folds.csv)
"""
import argparse
import itertools
import sys

import numpy as np
import pandas as pd
import geopandas as gpd

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--extra", default=None, help="csv with id,seg_id for new ungauged sites")
a = ap.parse_args()
K = a.k

EVAL = "data/basin_lists/v3b/maritime_eval_v3b.txt"
LABELS = "data/qc/regime_labels_v3b.csv"
SPINE = "data/spatial/nhm_upstream_accumulation.parquet"
QC = "data/spatial/gauge_area_qc.parquet"
INV = "data/spatial/gauge_inventory_combined.gpkg"
TS = "/uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN/caravan_unified/timeseries/csv/akmaritime"
OUT = "data/qc/spatial_folds_v3b.csv"
WIN = ("2010-10-01", "2024-09-30")
OW = range(4, 11)

ids = [l.strip() for l in open(EVAL) if l.strip()]
site = {b: b.split("_")[-1] for b in ids}

# ------------------------------------------------------------ gauges
try:
    g = gpd.read_parquet(QC)
    if g.crs is None:
        raise ValueError
except Exception:
    g = gpd.read_file(INV)
g["usgs_site_no"] = g["usgs_site_no"].astype(str)
g = g.drop_duplicates("usgs_site_no").set_index("usgs_site_no")
if "seg_id" not in g.columns:
    g = g.join(pd.read_parquet(QC).assign(usgs_site_no=lambda d: d.usgs_site_no.astype(str))
                 .drop_duplicates("usgs_site_no").set_index("usgs_site_no")[["seg_id"]])
nocoord = [s for s in site.values() if s not in g.index]
if nocoord:
    sys.exit(f"missing from gauge table: {nocoord}")

# ------------------------------------------------------------ terminal outlet walk
sp = pd.read_parquet(SPINE)
down = dict(zip(sp.seg_id, sp.to_segment))


def terminal(s):
    cur, n = s, 0
    while n < 50000:
        nxt = down.get(cur)
        if nxt is None or pd.isna(nxt) or nxt == 0 or nxt == cur or nxt not in down:
            return cur
        cur, n = nxt, n + 1
    raise RuntimeError(f"cycle walking from {s}")


j = pd.DataFrame({"basin_id": ids, "usgs_site_no": [site[b] for b in ids]})
j["seg_id"] = j.usgs_site_no.map(g["seg_id"])
if j.seg_id.isna().any():
    sys.exit(f"no seg_id for: {j[j.seg_id.isna()].usgs_site_no.tolist()}")
j["river_system"] = j.seg_id.map(terminal)

if "terminal" in sp.columns:  # cross-check against the spine's own column, if it is an id
    tcol = dict(zip(sp.seg_id, sp.terminal))
    agree = (j.seg_id.map(tcol) == j.river_system).mean()
    print(f"cross-check vs spine 'terminal' column: {agree:.0%} agree"
          + ("" if agree > 0.95 else "  (column may not be an outlet id -- walk result used)"))

# ------------------------------------------------------------ attributes
j["station_nm"] = j.usgs_site_no.map(g["station_nm"])
j["area_km2"] = j.usgs_site_no.map(g["nhm_area_km2"])
j["lon"] = gpd.GeoSeries(list(g.loc[j.usgs_site_no, "geometry"]), crs=g.crs).to_crs(4326).x.values


def scored(b):
    try:
        q = (pd.read_csv(f"{TS}/{b}.csv", parse_dates=["date"]).set_index("date")
               .streamflow.loc[WIN[0]:WIN[1]])
    except FileNotFoundError:
        return False
    return int(q[q.index.month.isin(OW)].notna().sum()) >= 365


j["scored"] = [scored(b) for b in j.basin_id]
lab = pd.read_csv(LABELS).set_index("basin_id")
j["regime"] = j.basin_id.map(lab["regime"])

# name each river system after its largest gauge
name = (j.sort_values("area_km2", ascending=False)
          .drop_duplicates("river_system").set_index("river_system")["station_nm"])

u = (j.groupby("river_system")
      .agg(n=("basin_id", "size"), n_scored=("scored", "sum"), lon=("lon", "mean"),
           melt=("regime", lambda s: (s == "melt").sum()),
           snow=("regime", lambda s: (s == "snow").sum()),
           rain=("regime", lambda s: (s == "rain").sum()))
      .reset_index().sort_values("lon").reset_index(drop=True))
u["system"] = u.river_system.map(name)
print(f"\n{len(u)} river systems hold the {len(j)} evaluation gauges")
print("multi-gauge systems (west to east):")
print(u[u.n > 1][["system", "n", "n_scored", "melt", "snow", "rain"]].to_string(index=False))
if len(u) < K:
    sys.exit(f"only {len(u)} river systems -- cannot make {K} folds")

# ------------------------------------------------------------ contiguous K-way cut
csc = np.concatenate([[0], np.cumsum(u.n_scored.values)])
ctot = np.concatenate([[0], np.cumsum(u.n.values)])
best = None
for cuts in itertools.combinations(range(1, len(u)), K - 1):
    e = (0,) + cuts + (len(u),)
    sc = [csc[e[i + 1]] - csc[e[i]] for i in range(K)]
    tot = [ctot[e[i + 1]] - ctot[e[i]] for i in range(K)]
    key = (max(sc), max(tot), float(np.std(sc)))
    if best is None or key < best[0]:
        best = (key, e)
e = best[1]
u["Kfold_group"] = 0
for i in range(K):
    u.loc[e[i]:e[i + 1] - 1, "Kfold_group"] = i + 1
j["Kfold_group"] = j.river_system.map(u.set_index("river_system")["Kfold_group"])

print("\nfolds (1 = west):")
print(j.groupby("Kfold_group")
       .agg(n=("basin_id", "size"), n_scored=("scored", "sum"),
            systems=("river_system", "nunique"),
            melt=("regime", lambda s: (s == "melt").sum()),
            snow=("regime", lambda s: (s == "snow").sum()),
            rain=("regime", lambda s: (s == "rain").sum()),
            lon_range=("lon", lambda s: f"{s.min():.1f} to {s.max():.1f}"))
       .to_string())

rain_folds = j[(j.regime == "rain") & j.scored].Kfold_group.value_counts().sort_index()
print(f"\nscored rain gauges by fold: {rain_folds.to_dict()}")

# ------------------------------------------------------------ TVT + write
for k in range(1, K + 1):
    val = k % K + 1
    j[f"TVT_Flag_basinwise_fold{k}"] = np.where(
        j.Kfold_group == k, "test", np.where(j.Kfold_group == val, "val", "train"))
j["river_system_name"] = j.river_system.map(name)
cols = (["basin_id", "usgs_site_no", "station_nm", "seg_id", "river_system",
         "river_system_name", "Kfold_group", "scored", "regime"]
        + [f"TVT_Flag_basinwise_fold{k}" for k in range(1, K + 1)])
j[cols].sort_values(["Kfold_group", "river_system", "usgs_site_no"]).to_csv(OUT, index=False)
print(f"\nwrote {OUT}")

# ------------------------------------------------------------ new ungauged sites
if a.extra:
    x = pd.read_csv(a.extra)
    x["river_system"] = x.seg_id.map(terminal)
    fold_of = u.set_index("river_system")["Kfold_group"]
    x["Kfold_group"] = x.river_system.map(fold_of)
    x["river_system_name"] = x.river_system.map(name)
    x["scoring_rule"] = np.where(
        x.Kfold_group.notna(),
        "score with the fold model that held this river system out",
        "river system holds no eval gauge: every fold model is out-of-sample")
    x.to_csv("data/qc/extra_site_folds.csv", index=False)
    print("\nnew ungauged sites:")
    print(x.to_string(index=False))
    print("wrote data/qc/extra_site_folds.csv")
