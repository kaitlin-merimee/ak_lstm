#!/usr/bin/env python
"""
build_basin_assignments.py -- one row per candidate maritime gauge: identity,
delineation QC, evaluation status and reason, regime + provenance, coverage,
river system, spatial fold, and UCalgary-style TVT flags.

Every one of the 93 candidate gauges appears, evaluated or not, so the table
is the single place every gauge and every exclusion is named.

    python src/build_basin_assignments.py
Writes data/protocol/basin_assignments_v3b.csv
"""
import pandas as pd
import geopandas as gpd

BASE = "data/basin_lists/maritime_eval.txt"
EVAL = "data/basin_lists/v3b/maritime_eval_v3b.txt"
QC = "data/spatial/gauge_area_qc.parquet"
INV = "data/spatial/gauge_inventory_combined.gpkg"
LAB = "data/qc/regime_labels_v3b.csv"
FOLDS = "data/qc/spatial_folds_v3b.csv"
MGMT = "data/qc/management_filter_v3.csv"
EXCL = "data/qc/eval_exclusions_v3b.csv"
TS = "/uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN/caravan_unified/timeseries/csv/akmaritime"
OUT = "data/protocol/basin_assignments_v3b.csv"
WIN = ("2010-10-01", "2024-09-30")
K = 5

base = [l.strip() for l in open(BASE) if l.strip()]
ev = set(l.strip() for l in open(EVAL) if l.strip())
ids = sorted(set(base) | ev)

# ---------------------------------------------------------------- gauge attributes
try:
    g = gpd.read_parquet(QC)
    if g.crs is None:
        raise ValueError
except Exception:
    g = gpd.read_file(INV)
g["usgs_site_no"] = g["usgs_site_no"].astype(str)
g = g.drop_duplicates("usgs_site_no").set_index("usgs_site_no")
ll = g.geometry.to_crs(4326)
g["lat"], g["lon"] = ll.y.round(5), ll.x.round(5)

t = pd.DataFrame({"basin_id": ids})
t["usgs_site_no"] = t.basin_id.str.split("_").str[-1]
for c in ["station_nm", "lat", "lon", "seg_id", "nhm_area_km2", "nwis_area_km2",
          "pct_diff", "area_qc_flag"]:
    t[c] = t.usgs_site_no.map(g[c]) if c in g.columns else None

# ---------------------------------------------------------------- status + reason
excl = pd.read_csv(EXCL, dtype={"usgs_site_no": str})
excl = excl[excl["drop"]].set_index("usgs_site_no")
mg = pd.read_csv(MGMT).set_index("basin_id")
FLAG = {"exclude_placement_offset": "fabric_resolution_limit",
        "exclude_subfabric": "fabric_resolution_limit",
        "exclude_regulated": "regulated_below_dam"}
FIXED = {"15019990": "regulated_hydropower_diversion (Tyee Lake)",
         "15011880": "no_data_in_scoring_window (record ends 1984)"}


def reason(r):
    if r.basin_id in ev:
        return ""
    s = r.usgs_site_no
    if s in FIXED:
        return FIXED[s]
    if s in excl.index:
        return FLAG.get(excl.loc[s, "area_qc_flag"], excl.loc[s, "area_qc_flag"])
    if r.basin_id in mg.index and not bool(mg.loc[r.basin_id, "keep"]):
        m = mg.loc[r.basin_id]
        return f"management_filter (dor={m.dor_pc_pva:g}, ire={m.ire_pc_sse:g})"
    return "UNKNOWN -- check"


t["eval_status"] = ["evaluated" if b in ev else "excluded" for b in t.basin_id]
t["exclusion_reason"] = t.apply(reason, axis=1)

# ---------------------------------------------------------------- regime
lab = pd.read_csv(LAB).set_index("basin_id")
for c in ["regime", "subregime", "regime_source", "low_confidence"]:
    t[c] = t.basin_id.map(lab[c]) if c in lab.columns else None
t = t.rename(columns={"low_confidence": "regime_low_confidence"})

# ---------------------------------------------------------------- coverage
def cov(b):
    try:
        q = (pd.read_csv(f"{TS}/{b}.csv", parse_dates=["date"]).set_index("date")
               .streamflow.loc[WIN[0]:WIN[1]])
    except FileNotFoundError:
        return 0, 0
    return int(q.notna().sum()), int(q[q.index.month.isin(range(4, 11))].notna().sum())


c = t.basin_id.map(cov)
t["n_obs_all"] = [x[0] for x in c]
t["n_obs_ow"] = [x[1] for x in c]


def n_train(b):
    try:
        q = (pd.read_csv(f"{TS}/{b}.csv", parse_dates=["date"]).set_index("date")
               .streamflow.loc["1981-10-01":"2010-09-30"])
    except FileNotFoundError:
        return 0
    return int(q.notna().sum())


t["n_obs_train"] = t.basin_id.map(n_train)
# fine-tuning needs record in the training window (Methods 2.2.3); RFC-style
# conceptual calibration needs roughly ten years (Walters et al. 2026)
t["ft_train_eligible"] = (t.n_obs_train >= 365) & (t.eval_status == "evaluated")
t["tier2_record_10yr"] = (t.n_obs_train >= 3652) & (t.eval_status == "evaluated")
t["scored_all"] = (t.n_obs_all >= 365) & (t.eval_status == "evaluated")
t["scored_ow"] = (t.n_obs_ow >= 365) & (t.eval_status == "evaluated")

# ---------------------------------------------------------------- folds
f = pd.read_csv(FOLDS).set_index("basin_id")
fc = ["river_system", "river_system_name", "Kfold_group"] + \
     [f"TVT_Flag_basinwise_fold{k}" for k in range(1, K + 1)]
for col in fc:
    t[col] = t.basin_id.map(f[col])
t["unseen"] = t.eval_status.map({"evaluated": "pending", "excluded": ""})

# ---------------------------------------------------------------- write + summary
t = t.sort_values(["eval_status", "Kfold_group", "river_system", "usgs_site_no"],
                  ascending=[False, True, True, True])
t.to_csv(OUT, index=False)

print(f"rows {len(t)}   evaluated {(t.eval_status == 'evaluated').sum()}   "
      f"excluded {(t.eval_status == 'excluded').sum()}")
print("\nexclusion reasons:")
print(t[t.eval_status == "excluded"]
      .assign(r=lambda d: d.exclusion_reason.str.split(" ").str[0])
      .groupby("r").usgs_site_no.apply(list).to_string())
e = t[t.eval_status == "evaluated"]
print("\nregime x scored (open-water):")
print(pd.crosstab(e.regime, e.scored_ow, margins=True).to_string())
print(f"\nscored all-season: {e.scored_all.sum()}   scored open-water: {e.scored_ow.sum()}")
print(f"fine-tuning eligible: {e.ft_train_eligible.sum()}   of which scored open-water: {(e.ft_train_eligible & e.scored_ow).sum()}")
print(f"ten-year training record (Tier 2 conceptual calibration): {e.tier2_record_10yr.sum()}")
print("\nfold x regime (scored open-water):")
print(pd.crosstab(e[e.scored_ow].Kfold_group, e[e.scored_ow].regime, margins=True).to_string())
if (t.exclusion_reason == "UNKNOWN -- check").any():
    print("\nWARNING: unexplained exclusions:",
          t[t.exclusion_reason == "UNKNOWN -- check"].usgs_site_no.tolist())
print(f"\nwrote {OUT}")
