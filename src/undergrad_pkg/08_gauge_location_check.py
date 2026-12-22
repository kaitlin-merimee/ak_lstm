"""Step 8 - are the GAUGE COORDINATES consistent with the USGS-published basins, and how precise are they?

For each gauge that has a USGS reference polygon:
  * is our gauge point inside the USGS basin? if not, how far outside?
  * where does the main stem leave the USGS polygon (= the likely true outlet) and how far is that from our gauge point?
  * how precise are the NWIS coordinates (accuracy code / method / datum) and do they match the coordinates we used?

    python 08_gauge_location_check.py              # needs internet for the NWIS accuracy fields
    python 08_gauge_location_check.py --no-nwis
Needs steps 1, 3 and 7 already run. Output: OUT/gauge_location_check.csv
"""
import argparse, time
import numpy as np, pandas as pd, geopandas as gpd, shapely
from shapely.ops import nearest_points
from akh_common import *

ap = argparse.ArgumentParser(); ap.add_argument("--no-nwis", action="store_true"); args = ap.parse_args()
CRS = "EPSG:3338"; pkg = OUT / "ak_handoff_package.gpkg"
ug = pd.read_csv(OUT / "usgs_gauges.csv", dtype={"site_no": str})
refb = gpd.read_file(pkg, layer="usgs_reference_basins").to_crs(CRS)
segs = gpd.read_file(pkg, layer="hydrofabric_segments").to_crs(CRS); segs["seg_id"] = pd.to_numeric(segs["seg_id"]).astype("int64")
pois = gpd.read_file(pkg, layer="hydrofabric_pois").to_crs(CRS)
poicol = pick(pois, ["segment_id"], "poi segment_id"); pois["segment_id"] = pd.to_numeric(pois[poicol], errors="coerce")
acol = pick(segs, ["upstream_area_km2"], "upstream_area_km2")
g = gpd.GeoDataFrame(ug.dropna(subset=["lat", "lon"]), geometry=gpd.points_from_xy(ug.dropna(subset=["lat", "lon"])["lon"], ug.dropna(subset=["lat", "lon"])["lat"]), crs=4326).to_crs(CRS).set_index("site_no")

# ---------- NWIS coordinate precision (new Water Data API) ----------
acc = None
if not args.no_nwis:
    try:
        from dataretrieval import waterdata as wd
        out = []
        ids = ["USGS-" + s for s in refb["site_no"].unique()]
        for i in range(0, len(ids), 40):
            df, _ = wd.get_monitoring_locations(monitoring_location_id=ids[i:i + 40]); out.append(df); time.sleep(0.3)
        A = pd.concat(out, ignore_index=True)
        keep = [c for c in ("monitoring_location_id", "horizontal_positional_accuracy_code", "horizontal_positional_accuracy",
                            "horizontal_position_method_code", "horizontal_position_method_name", "original_horizontal_datum_name") if c in A.columns]
        acc = A[keep].copy(); acc["site_no"] = acc["monitoring_location_id"].str.replace("USGS-", "", regex=False)
        if "geometry" in A.columns:
            nw = gpd.GeoSeries(A.geometry.values, crs=4326).to_crs(CRS); acc["_nwis_pt"] = nw.values
        acc = acc.drop(columns="monitoring_location_id").drop_duplicates("site_no").set_index("site_no")
        print(f"[ok] NWIS coordinate-accuracy fields for {len(acc)} sites: {list(acc.columns)}")
    except Exception as e:
        print(f"[WARN] NWIS pull failed ({e.__class__.__name__}: {e}); continuing without accuracy fields")

# ---------- per-gauge geometry checks ----------
rows = []
for site, grp in refb.groupby("site_no"):
    if site not in g.index: continue
    gp = g.loc[site].geometry
    poly = grp.loc[grp.geometry.distance(gp).idxmin()].geometry   # alternate-condition basins: nearest one
    rec = dict(site_no=site, gauge_inside_usgs_basin=bool(poly.contains(gp)), gauge_to_usgs_basin_m=float(poly.distance(gp)))
    out_pt = None
    cand = segs[segs.intersects(poly)].copy()
    if len(cand):
        cand["inside_len"] = [s.intersection(poly).length for s in cand.geometry]
        cand = cand[cand["inside_len"] > 50]
    if len(cand):
        m = cand.loc[cand[acol].idxmax()]                         # main stem inside the USGS basin
        pp = pois[pois["segment_id"] == m["seg_id"]]
        inside = m.geometry.intersection(poly)
        target = pp.iloc[0].geometry if len(pp) else gp
        out_pt = nearest_points(inside, target)[0]                # end of the inside piece closest to the segment's downstream POI
        rec.update(usgs_outlet_seg_id=int(m["seg_id"]), usgs_outlet_seg_upstream_km2=float(m[acol]), gauge_to_usgs_outlet_m=float(gp.distance(out_pt)))
    if acc is not None and site in acc.index:
        a = acc.loc[site]
        for c in acc.columns:
            if c != "_nwis_pt": rec[c] = a[c]
        if "_nwis_pt" in acc.columns and a["_nwis_pt"] is not None:
            npt = a["_nwis_pt"]
            rec["our_coords_vs_nwis_current_m"] = float(gp.distance(npt))
            rec["nwis_pt_to_usgs_basin_m"] = float(poly.distance(npt))          # same test, but with the UNMODIFIED NWIS coordinate
            if out_pt is not None: rec["nwis_pt_to_usgs_outlet_m"] = float(npt.distance(out_pt))
    rows.append(rec)
R = pd.DataFrame(rows)
R["location_tier"] = np.select([R["gauge_to_usgs_basin_m"] <= 150, R["gauge_to_usgs_basin_m"] <= 1000],
                               ["gauge within 150 m of USGS basin", "gauge 150 m - 1 km outside USGS basin"], default="gauge > 1 km outside USGS basin")
keep = [c for c in ("model_role", "exclusion_reason_all", "area_qc_flag", "nwis_name") if c in ug.columns]
R = R.merge(ug[["site_no"] + keep], on="site_no", how="left")
cmpf = OUT / "basin_vs_usgs_reference.csv"
if cmpf.exists():
    R = R.merge(pd.read_csv(cmpf, dtype={"site_no": str})[["site_no", "iou", "overlap_tier", "ref_vs_nwis_area_pct"]], on="site_no", how="left")
if "nwis_pt_to_usgs_basin_m" in R:
    R["nwis_location_tier"] = np.select([R["nwis_pt_to_usgs_basin_m"] <= 150, R["nwis_pt_to_usgs_basin_m"] <= 1000],
                                        ["NWIS point within 150 m of USGS basin", "NWIS point 150 m - 1 km outside"], default="NWIS point > 1 km outside")
R = R.sort_values("gauge_to_usgs_basin_m", ascending=False)
R.to_csv(OUT / "gauge_location_check.csv", index=False)

with pd.option_context("display.width", 260, "display.max_columns", 40, "display.max_colwidth", 38):
    print(f"\n[ok] {len(R)} gauges with a USGS polygon")
    print(R["location_tier"].value_counts().to_string())
    if "model_role" in R: print("\n", pd.crosstab(R["location_tier"], R["model_role"]).to_string())
    if "iou" in R: print("\nmedian IoU by tier:\n", R.groupby("location_tier")["iou"].median().round(2).to_string())
    for c in ("horizontal_positional_accuracy", "horizontal_position_method_name", "original_horizontal_datum_name"):
        if c in R: print(f"\n{c} x location tier:\n", pd.crosstab(R[c].fillna("n/a"), R["location_tier"]).to_string())
    if "nwis_location_tier" in R:
        print("\nTIER USING THE UNMODIFIED NWIS COORDINATE:\n", R["nwis_location_tier"].value_counts().to_string())
        print("\nour-coordinate tier (rows) x NWIS-coordinate tier (cols):\n", pd.crosstab(R["location_tier"], R["nwis_location_tier"]).to_string())
    if "our_coords_vs_nwis_current_m" in R:
        print("\nour coordinates vs current NWIS coordinates (m):", R["our_coords_vs_nwis_current_m"].describe().round(0).to_dict())
    cols = [c for c in ("site_no", "nwis_name", "gauge_to_usgs_basin_m", "nwis_pt_to_usgs_basin_m", "our_coords_vs_nwis_current_m", "iou", "horizontal_positional_accuracy", "horizontal_position_method_name") if c in R]
    print("\nworst 15 (gauge furthest outside the USGS basin):\n", R.head(15)[cols].round(2).to_string(index=False))
print(f"\n[done] {OUT/'gauge_location_check.csv'}")
