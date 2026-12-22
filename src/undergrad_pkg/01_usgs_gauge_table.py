"""Step 1 - master USGS gauge table: modeling role, regime, folds, management flags, HydroATLAS statics,
and fresh period-of-record / stage / field-measurement info from the NEW USGS Water Data API.

    python 01_usgs_gauge_table.py            # full run (needs internet; use a login node)
    python 01_usgs_gauge_table.py --no-nwis  # skip the USGS pull (use existing period-of-record csv only)

Output: OUT/usgs_gauges.csv and OUT/usgs_gauges.gpkg  (OUT defaults to <repo>/data/handoff_undergrad)
Optional: export API_USGS_PAT=<free key from api.waterdata.usgs.gov/signup> if you hit rate limits (HTTP 429).
"""
import argparse, time
import numpy as np, pandas as pd
from akh_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--no-nwis", action="store_true")
ap.add_argument("--no-field", action="store_true", help="skip field-measurement counts (slowest call)")
args = ap.parse_args()
paths = P()

# ---------- 1. modeling-role backbone: assignments (93) + area-QC ledger (110) + interior donors ----------
A = read_csv_ids(paths["assign"])
A["site_no"] = A[pick(A, ["usgs_site_no", "site_no", "gauge_id", "basin_id", "site_id"], "site id")].map(norm_site)
A = A.dropna(subset=["site_no"]).drop_duplicates("site_no").set_index("site_no")
Q = pd.read_parquet(paths["area_qc"])
Q["site_no"] = Q[pick(Q, ["usgs_site_no", "site_no", "gauge_id"], "site id (area_qc)")].map(norm_site)
Q = Q.dropna(subset=["site_no"]).drop_duplicates("site_no").set_index("site_no")
M = A.combine_first(Q)                      # assignments win; the ledger fills in the gauges not in the eval table
M["in_eval_table"] = M.index.isin(A.index)
M["in_area_qc_ledger"] = M.index.isin(Q.index)

reason_col = pick(M, ["exclusion_reason"], "exclusion_reason", required=False)
ex_flags = [c for c in M.columns if c.lower().startswith("exclude_") and M[c].dtype == bool]
def _reason(r):
    s = str(r[reason_col]).strip() if reason_col and pd.notna(r[reason_col]) else ""
    if s and s.lower() not in ("nan", "none"):
        return s
    return "; ".join(c for c in ex_flags if bool(r[c]))
M["exclusion_reason_all"] = M.apply(_reason, axis=1)
M["model_role"] = np.select(
    [M["in_eval_table"] & (M["exclusion_reason_all"] == ""), M["in_eval_table"], ~M["in_eval_table"]],
    ["evaluated", "excluded_from_eval", "not_in_eval_table (area-QC ledger only)"], default="unknown")

# fine-tuning role (uses the v3b columns; seven no-training-record gauges shown as test-only *candidates*)
ft = pick(M, ["ft_train_eligible"], "ft_train_eligible", required=False)
sa, so = pick(M, ["scored_all"], "scored_all", False), pick(M, ["scored_ow"], "scored_ow", False)
if ft and (sa or so):
    eligible = M[ft].fillna(False).astype(bool)
    scored = (M[sa].fillna(False).astype(bool) if sa else False) | (M[so].fillna(False).astype(bool) if so else False)
    ev = M["model_role"] == "evaluated"
    M["finetune_role"] = np.select(
        [ev & eligible & scored, ev & eligible & ~scored, ev & ~eligible & scored],
        ["train_and_scored", "train_only", "test_only_candidate"], default="")

# interior-AK donors (training only; never evaluated)
if paths["interior"]:
    I = pd.read_parquet(paths["interior"])
    idc = pick(I, ["usgs_site_no", "site_no", "gauge_id", "site_id"], "interior donor id", required=False)
    if idc:
        I["site_no"] = I[idc].map(norm_site)
        I = I.dropna(subset=["site_no"]).drop_duplicates("site_no").set_index("site_no")
        I = I[~I.index.isin(M.index)].copy()
        I["model_role"] = "donor_interior_ak"
        M = pd.concat([M, I], sort=False)
        for c in ("in_eval_table", "in_area_qc_ledger"):
            M[c] = M[c].fillna(False).astype(bool)
        print(f"[info] added {len(I)} interior-AK donor gauges")
M.index.name = "site_no"
M = M.reset_index()
M["usgs_id"] = "USGS-" + M["site_no"]

# coordinates (assignments/inventory first; NWIS fills gaps below)
latc = pick(M, ["lat", "latitude", "gauge_lat", "dec_lat_va"], "lat", False)
lonc = pick(M, ["lon", "longitude", "gauge_lon", "dec_long_va"], "lon", False)
M["lat"] = M[latc] if latc else np.nan
M["lon"] = M[lonc] if lonc else np.nan
M["coord_source"] = "assignments table (snapped onto an NHM segment - NOT the NWIS point)"

# ---------- 2. NWIS (new Water Data API) ----------
def chunks(seq, n):
    seq = list(seq)
    for i in range(0, len(seq), n):
        yield seq[i:i + n]

def _col(df, cands):
    return pick(df, cands, "?", required=False)

def pull_nwis(ids, do_field=True):
    from dataretrieval import waterdata as wd
    out = {}
    # (a) site info
    loc = []
    for ch in chunks(ids, 40):
        df, _ = wd.get_monitoring_locations(monitoring_location_id=ch)
        loc.append(df); time.sleep(0.3)
    loc = pd.concat(loc, ignore_index=True)
    keep = ["monitoring_location_id", "monitoring_location_name", "site_type", "drainage_area", "contributing_drainage_area",
            "altitude", "hydrologic_unit_code", "time_zone_abbreviation", "state_name"]
    L = loc[[c for c in keep if c in loc.columns]].copy()
    if "geometry" in loc.columns:
        L["nwis_lon"] = loc.geometry.x.values; L["nwis_lat"] = loc.geometry.y.values
    L = L.rename(columns={"monitoring_location_name": "nwis_name", "site_type": "nwis_site_type", "drainage_area": "nwis_da_sqmi",
                          "contributing_drainage_area": "nwis_contrib_da_sqmi", "altitude": "nwis_alt_ft",
                          "hydrologic_unit_code": "nwis_huc"})
    if "nwis_da_sqmi" in L:
        L["nwis_da_km2_current"] = pd.to_numeric(L["nwis_da_sqmi"], errors="coerce") * 2.58999
    out["loc"] = L.drop_duplicates("monitoring_location_id")
    # (b) period of record per parameter
    ts = []
    for ch in chunks(ids, 25):
        df, _ = wd.get_time_series_metadata(monitoring_location_id=ch, parameter_code=["00060", "00065"], skip_geometry=True)
        ts.append(df); time.sleep(0.3)
    ts = pd.concat(ts, ignore_index=True)
    ts["begin_"] = pd.to_datetime(ts[_col(ts, ["begin_utc", "begin"])], errors="coerce", utc=True).dt.tz_localize(None)
    ts["end_"] = pd.to_datetime(ts[_col(ts, ["end_utc", "end"])], errors="coerce", utc=True).dt.tz_localize(None)
    stat = _col(ts, ["statistic_id"])
    def agg(sub, prefix):
        g = sub.groupby("monitoring_location_id").agg(**{f"{prefix}_begin": ("begin_", "min"), f"{prefix}_end": ("end_", "max")})
        return g
    q = ts[ts["parameter_code"] == "00060"]
    parts = [agg(q[q[stat] == "00003"], "q_daily") if stat else agg(q, "q_daily"),
             agg(q[q[stat] != "00003"], "q_sub_daily") if stat else None,
             agg(ts[ts["parameter_code"] == "00065"], "stage_any")]
    out["ts"] = pd.concat([p for p in parts if p is not None], axis=1).reset_index()
    # (c) field discharge measurements (useful for rating curves / the PC method / ADCP comparison)
    if do_field:
        fm = []
        for ch in chunks(ids, 15):
            try:
                df, _ = wd.get_field_measurements(monitoring_location_id=ch, parameter_code="00060", skip_geometry=True)
                fm.append(df[["monitoring_location_id", "time"]])
            except Exception as e:
                print(f"[warn] field-measurement chunk failed ({e.__class__.__name__}); continuing")
            time.sleep(0.3)
        if fm:
            fm = pd.concat(fm, ignore_index=True)
            fm["time"] = pd.to_datetime(fm["time"], errors="coerce", utc=True).dt.tz_localize(None)
            out["fm"] = fm.groupby("monitoring_location_id").agg(n_field_q_meas=("time", "size"),
                        first_field_q_meas=("time", "min"), last_field_q_meas=("time", "max")).reset_index()
    return out

if not args.no_nwis:
    try:
        res = pull_nwis(M["usgs_id"].tolist(), do_field=not args.no_field)
        M = M.merge(res["loc"], left_on="usgs_id", right_on="monitoring_location_id", how="left").drop(columns="monitoring_location_id")
        for k in ("ts", "fm"):
            if k in res:
                M = M.merge(res[k], left_on="usgs_id", right_on="monitoring_location_id", how="left").drop(columns="monitoring_location_id")
        if "nwis_lat" in M:   # NWIS coordinates are the truth; the assignments-table points were snapped onto segments and sit km away
            M["lat_assignments"], M["lon_assignments"] = M["lat"], M["lon"]
            hn = M["nwis_lat"].notna() & M["nwis_lon"].notna()
            dy = (M["lat_assignments"] - M["nwis_lat"]) * 110.57
            dx = (M["lon_assignments"] - M["nwis_lon"]) * 111.32 * np.cos(np.radians(M["nwis_lat"]))
            M["coord_offset_assignments_vs_nwis_m"] = (np.hypot(dx, dy) * 1000).round(0)
            M["coord_source"] = np.where(hn, "NWIS Water Data API (unmodified)", M["coord_source"])
            M["lat"] = M["nwis_lat"].where(hn, M["lat_assignments"]); M["lon"] = M["nwis_lon"].where(hn, M["lon_assignments"])
        if "q_daily_end" in M:
            M["q_daily_active_last_365d"] = M["q_daily_end"] >= (pd.Timestamp.today() - pd.Timedelta(days=365))
            M["q_daily_por_years"] = (M["q_daily_end"] - M["q_daily_begin"]).dt.days / 365.25
        print(f"[ok] NWIS pull done: {M['nwis_name'].notna().sum()}/{len(M)} sites matched")
    except Exception as e:
        print(f"[WARN] NWIS pull failed: {e.__class__.__name__}: {e}\n       continuing with the local period-of-record csv only")
if paths["por_csv"]:
    por = read_csv_ids(paths["por_csv"])
    c = pick(por, ["usgs_site_no", "site_no", "gauge_id", "site_id"], "id (por csv)", required=False)
    if c:
        por["site_no"] = por[c].map(norm_site)
        por = por.dropna(subset=["site_no"]).drop_duplicates("site_no").drop(columns=[c])
        por.columns = ["site_no"] + [f"por_csv_{x}" for x in por.columns if x != "site_no"]
        M = M.merge(por, on="site_no", how="left")

# ---------- 3. HydroATLAS statics from the Caravan attribute files ----------
STATICS = ["dor_pc_pva", "ire_pc_sse", "area", "ele_mt_sav", "slp_dg_sav", "gla_pc_sse", "snw_pc_syr", "lka_pc_sse",
           "for_pc_sse", "prm_pc_sse", "pre_mm_syr", "tmp_dc_syr", "pet_mm_syr", "run_mm_syr", "ari_ix_sav", "cmi_ix_syr",
           "swc_pc_syr", "urb_pc_sse", "kar_pc_sse", "ppd_pk_sav"]
files = find_caravan_attr_files("hydroatlas")
if files:
    H = pd.concat([pd.read_csv(f).assign(_ds=ds) for ds, f in files.items()], ignore_index=True)
    H["site_no"] = H[pick(H, ["gauge_id"], "gauge_id (hydroatlas)")].map(norm_site)
    H = H.dropna(subset=["site_no"]).drop_duplicates("site_no")
    have = [c for c in STATICS if c in H.columns]
    H = H[["site_no", "_ds"] + have].rename(columns={"_ds": "caravan_subset", **{c: f"ha_{c}" for c in have}})
    M = M.merge(H, on="site_no", how="left")
    if "ha_dor_pc_pva" in M and "ha_ire_pc_sse" in M:   # same rule as the v3 management filter
        M["managed_dor_ge5_or_ire_ge2"] = ((M["ha_dor_pc_pva"] >= 5) | (M["ha_ire_pc_sse"] >= 2)).astype("object").where(M["ha_dor_pc_pva"].notna() | M["ha_ire_pc_sse"].notna())
    print(f"[ok] HydroATLAS statics joined for {M['caravan_subset'].notna().sum()} gauges ({len(have)} attributes)")
else:
    print("[WARN] no Caravan hydroatlas attribute files found; set AKH_CARAVAN=/path/to/caravan_unified and rerun")

# ---------- 4. write ----------
front = ["site_no", "usgs_id", "nwis_name", "model_role", "exclusion_reason_all", "finetune_role", "regime", "subregime", "regime_source",
         "lat", "lon", "coord_source", "seg_id", "river_system", "Kfold_group", "managed_dor_ge5_or_ire_ge2", "q_daily_begin", "q_daily_end",
         "q_daily_por_years", "q_daily_active_last_365d"]
M = M[[c for c in front if c in M.columns] + [c for c in M.columns if c not in front]]
M = to_str_dates(M.copy())
M.to_csv(OUT / "usgs_gauges.csv", index=False)
import geopandas as gpd
G = M.dropna(subset=["lat", "lon"])
gpd.GeoDataFrame(G, geometry=gpd.points_from_xy(G["lon"], G["lat"]), crs="EPSG:4326").to_file(OUT / "usgs_gauges.gpkg", layer="usgs_gauges", driver="GPKG")
print(f"[done] {len(M)} gauges -> {OUT/'usgs_gauges.csv'}  ({len(G)} with coordinates)")
print(M["model_role"].value_counts().to_string())
if "finetune_role" in M:
    print(M["finetune_role"].replace("", np.nan).value_counts().to_string())
