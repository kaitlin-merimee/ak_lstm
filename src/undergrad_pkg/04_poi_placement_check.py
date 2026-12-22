"""Diagnose WHY gauges fail the area check: where did the fabric put each gauge's POI relative to the real gauge?
Needs OUT/usgs_gauges.csv (step 1; `python 01_usgs_gauge_table.py --no-nwis` is enough).

    python 04_poi_placement_check.py

Per gauge: POI segment, distance from the real gauge to the POI point, whether that segment matches the seg_id we used,
the segment's own catchment area, and whether even that SINGLE catchment is larger than the USGS drainage area
(= a true resolution limit: no upstream dissolve can get the area right).
"""
import numpy as np, pandas as pd, geopandas as gpd, pyogrio
from akh_common import *

paths = P()
if not paths["fabric"]:
    sys.exit("[ERROR] NHM_19.gpkg not found (set AKH_FABRIC)")
u = pd.read_csv(OUT / "usgs_gauges.csv", dtype={"site_no": str})
u = u.dropna(subset=["lat", "lon"])
area_c = pick(u, ["nwis_area_km2", "nwis_da_km2_current"], "USGS area", required=False)
if area_c == "nwis_area_km2" and "nwis_da_km2_current" in u:
    u["usgs_area_km2"] = u["nwis_area_km2"].fillna(u["nwis_da_km2_current"])
else:
    u["usgs_area_km2"] = u[area_c] if area_c else np.nan
g = gpd.GeoDataFrame(u, geometry=gpd.points_from_xy(u["lon"], u["lat"]), crs=4326).to_crs("EPSG:3338")

lay = {l.lower(): l for l, _ in pyogrio.list_layers(paths["fabric"])}
poi = gpd.read_file(paths["fabric"], layer=lay["poi"]).to_crs("EPSG:3338")
cat = gpd.read_file(paths["fabric"], layer=lay["catchment"], read_geometry=False)
seg = gpd.read_file(paths["fabric"], layer=lay["nsegment"], read_geometry=False)
cat_area = dict(zip(pd.to_numeric(cat["cat_id"]), cat["areasqkm"]))
seg_len = dict(zip(pd.to_numeric(seg["seg_id"]), seg["lengthkm"]))
poi["tg"] = poi["type_gages"].astype(str)

rows = []
for _, r in g.iterrows():
    hit = poi[poi["tg"].str.contains(r["site_no"], regex=False)]
    rec = {"site_no": r["site_no"], "group": "resolution_limit" if "resolution" in str(r.get("exclusion_reason_all", "")).lower() else r["model_role"],
           "usgs_area_km2": r["usgs_area_km2"], "seg_id_used": r.get("seg_id"), "has_gage_poi": len(hit) > 0}
    if len(hit):
        h = hit.iloc[0]; s = int(h["segment_id"])
        rec.update(poi_segment_id=s, gage_source=h.get("gage_source"), dist_gauge_to_poi_m=r.geometry.distance(h.geometry),
                   poi_types=",".join(c[5:] for c in poi.columns if c.startswith("type_") and c != "type_gages" and pd.notna(h[c]) and str(h[c]) not in ("", "0", "nan")),
                   own_catchment_km2=cat_area.get(s), seg_length_km=seg_len.get(s))
        rec["seg_matches_used"] = (pd.notna(rec["seg_id_used"]) and int(rec["seg_id_used"]) == s)
        rec["single_catchment_exceeds_usgs_area"] = bool(pd.notna(rec["own_catchment_km2"]) and pd.notna(r["usgs_area_km2"]) and rec["own_catchment_km2"] > 1.1 * r["usgs_area_km2"])
    rows.append(rec)
R = pd.DataFrame(rows)
R.to_csv(OUT / "poi_placement_check.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(R[R["group"] == "resolution_limit"].round(2).to_string(index=False))
    print("\nBy group (median distance gauge->POI in m, share with single catchment > USGS area, share with POI):")
    print(R.groupby("group").agg(n=("site_no", "size"), has_poi=("has_gage_poi", "mean"),
          med_dist_m=("dist_gauge_to_poi_m", "median"), seg_matches=("seg_matches_used", "mean"),
          catch_too_big=("single_catchment_exceeds_usgs_area", "mean")).round(2).to_string())
print(f"\n[done] {OUT/'poi_placement_check.csv'}")
