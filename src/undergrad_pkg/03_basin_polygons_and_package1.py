"""Step 3 - delineate basin polygons (gauged + i-gauge + surveyed-ungauged sites) on the NHM fabric, QA them against
USGS drainage area (KEEPING the bad ones, labelled - they are the failure-mode cases), attach static attributes, and
write ONE GeoPackage for the undergrad:  OUT/ak_handoff_package.gpkg

    python 03_basin_polygons_and_package.py
    python 03_basin_polygons_and_package.py --survey-csv OUT/survey_sites.csv   # site_id,name,lat,lon[,date]

Method (same logic as notebook 03 cell I): site -> seg_id -> walk UPSTREAM over the routing spine -> dissolve the
fabric catchments (cat_id == seg_id). Gauged sites use the seg_id from gauge_area_qc; i-gauges/survey sites are snapped
to the nearest fabric segment. Areas are computed in EPSG:3338 (Alaska Albers, equal-area); layers are written in EPSG:4326.
"""
import argparse, collections
import numpy as np, pandas as pd, geopandas as gpd, shapely
from akh_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--survey-csv", default=str(OUT / "field_notes.csv" if (OUT / "field_notes.csv").exists() else OUT / "survey_sites.csv"),
                help="digitized field notes (needs site_id, lat, lon; rows with site_type=ungauged are delineated) or a bare survey_sites.csv")
ap.add_argument("--snap-max-m", type=float, default=1000.0, help="max distance to snap a point to a fabric segment")
ap.add_argument("--no-attrs", action="store_true", help="skip the BasinATLAS overlay")
args = ap.parse_args()
paths = P()
AREA_CRS = "EPSG:3338"

def clean(g):
    g = shapely.make_valid(g)
    if g.geom_type == "GeometryCollection":
        parts = [p for p in g.geoms if p.geom_type in ("Polygon", "MultiPolygon")]
        g = shapely.union_all(parts) if parts else g
    return g

# ---------- routing spine + catchments ----------
sp = pd.read_parquet(paths["spine"])
sid, tid = pick(sp, ["seg_id"], "seg_id"), pick(sp, ["to_segment", "tosegment"], "to_segment")
aid, nid = pick(sp, ["upstream_area_km2"], "upstream_area_km2", False), pick(sp, ["n_upstream"], "n_upstream", False)
sp[sid] = sp[sid].astype("int64")
sp[tid] = pd.to_numeric(sp[tid], errors="coerce").fillna(0).astype("int64")
spine_ids = set(sp[sid])
rev = collections.defaultdict(list)
for s, t in zip(sp[sid], sp[tid]):
    rev[t].append(s)

def upstream(seg):
    seen, stack = set(), [seg]
    while stack:
        s = stack.pop()
        if s in seen: continue
        seen.add(s); stack.extend(rev.get(s, []))
    return seen

cats = gpd.read_file(paths["core_cats"])
ccol = best_id_col(cats, spine_ids)
cats = cats.to_crs(AREA_CRS); cats["seg_id"] = pd.to_numeric(cats[ccol]).astype("int64")
n_invalid = int((~cats.geometry.is_valid).sum())
cats["geometry"] = [clean(g) for g in cats.geometry]
cats = cats.dissolve(by="seg_id", as_index=False)[["seg_id", "geometry"]]
cgeom = dict(zip(cats["seg_id"], cats.geometry))
print(f"[info] catchments: {len(cats)} (id column '{ccol}'); spine segments: {len(sp)}")

# ---------- sites ----------
rows = []
if (OUT / "usgs_gauges.csv").exists():
    u = pd.read_csv(OUT / "usgs_gauges.csv", dtype={"site_no": str})
    ref = u[[c for c in ("nwis_area_km2", "nwis_da_km2_current") if c in u.columns]].bfill(axis=1).iloc[:, 0] if any(c in u.columns for c in ("nwis_area_km2", "nwis_da_km2_current")) else np.nan
    for i, r in u.iterrows():
        rows.append(dict(site_id=r["site_no"], site_type="usgs_gauge", name=r.get("nwis_name"), lat=r.get("lat"), lon=r.get("lon"),
                         seg_id=r.get("seg_id"), ref_area_km2=ref.iloc[i] if hasattr(ref, "iloc") else np.nan,
                         model_role=r.get("model_role"), exclusion_reason=r.get("exclusion_reason_all"),
                         finetune_role=r.get("finetune_role"), regime=r.get("regime"), subregime=r.get("subregime")))
else:
    print("[WARN] usgs_gauges.csv not found - run step 1 first; continuing without USGS gauges")
if (OUT / "igauges.csv").exists():
    g = pd.read_csv(OUT / "igauges.csv", dtype=str)
    for _, r in g.iterrows():
        rows.append(dict(site_id=r["lid"], site_type="igauge", name=r.get("nwps_name"), lat=pd.to_numeric(r.get("lat")), lon=pd.to_numeric(r.get("lon")),
                         seg_id=np.nan, ref_area_km2=np.nan, model_role="igauge_in_akigage" if str(r.get("in_caravan_akigage")) == "True" else "igauge_not_in_akigage"))
sv = Path(args.survey_csv)
if sv.exists():
    s = pd.read_csv(sv, dtype={"site_id": str})
    if "site_type" in s.columns:
        s = s[s["site_type"].astype(str).str.lower().isin(["ungauged", "ungaged", "survey_ungauged"])]
    s = s.dropna(subset=["lat", "lon"]).drop_duplicates("site_id")
    for _, r in s.iterrows():
        rows.append(dict(site_id=r["site_id"], site_type="survey_ungauged", name=r.get("site_name", r.get("name")),
                         lat=r.get("lat"), lon=r.get("lon"), seg_id=np.nan, ref_area_km2=np.nan, model_role="ungauged_survey"))
else:
    print(f"[info] no survey csv at {sv} (fine for now - rerun after the field notes are digitized)")
S = pd.DataFrame(rows)
S["seg_id"] = pd.to_numeric(S["seg_id"], errors="coerce")
S["seg_source"] = np.where(S["seg_id"].isin(spine_ids), "gauge_area_qc", "")
S.loc[~S["seg_id"].isin(spine_ids), "seg_id"] = np.nan

# ---------- snap sites that have no seg_id ----------
need = S["seg_id"].isna() & S["lat"].notna() & S["lon"].notna()
S["snap_dist_m"] = np.nan; S["n_segs_within_250m"] = np.nan
if need.any():
    if not paths["fabric"]:
        print("[WARN] NHM_19.gpkg not found -> cannot snap i-gauges / survey sites (set AKH_FABRIC)")
    else:
        import pyogrio
        lyr = [l for l, _ in pyogrio.list_layers(paths["fabric"]) if "nsegment" in l.lower()][0]
        segs = gpd.read_file(paths["fabric"], layer=lyr)
        scol = best_id_col(segs, spine_ids)
        segs = segs[pd.to_numeric(segs[scol], errors="coerce").isin(spine_ids)].to_crs(AREA_CRS)
        segs["seg_id"] = pd.to_numeric(segs[scol]).astype("int64")
        pts = gpd.GeoDataFrame(S[need][["site_id"]].copy(), geometry=gpd.points_from_xy(S.loc[need, "lon"], S.loc[need, "lat"]), crs=4326).to_crs(AREA_CRS)
        j = gpd.sjoin_nearest(pts, segs[["seg_id", "geometry"]], how="left", max_distance=args.snap_max_m, distance_col="d")
        j = j[~j.index.duplicated(keep="first")]
        S.loc[j.index, "seg_id"] = j["seg_id"].values; S.loc[j.index, "snap_dist_m"] = j["d"].values
        S.loc[j.index[j["seg_id"].notna()], "seg_source"] = "snapped_to_nearest_segment"
        qi, _ = segs.sindex.query(pts.geometry.buffer(250), predicate="intersects")
        S.loc[pts.index, "n_segs_within_250m"] = np.bincount(qi, minlength=len(pts))
        print(f"[info] snapped {int(j['seg_id'].notna().sum())}/{int(need.sum())} sites (max {args.snap_max_m:.0f} m)")
S["snap_flag"] = np.select([S["snap_dist_m"] > 250, S["n_segs_within_250m"] > 1], ["snap_far_gt250m", "snap_ambiguous_multiple_segments"], default="")

# ---------- delineate ----------
spa = dict(zip(sp[sid], sp[aid])) if aid else {}
spn = dict(zip(sp[sid], sp[nid])) if nid else {}
out = []
for _, r in S[S["seg_id"].notna()].iterrows():
    seg = int(r["seg_id"]); up = upstream(seg)
    have = [cgeom[i] for i in up if i in cgeom]
    if not have: continue
    geom = clean(shapely.union_all(have))
    d = r.to_dict(); d.update(outlet_seg_id=seg, n_upstream_segments=len(up), n_catchments_missing_geom=len(up) - len(have),
                              area_km2_poly=geom.area / 1e6, area_km2_spine=spa.get(seg, np.nan), geometry=geom)
    out.append(d)
B = gpd.GeoDataFrame(out, geometry="geometry", crs=AREA_CRS)
B["spine_vs_poly_pct"] = 100 * (B["area_km2_poly"] - B["area_km2_spine"]) / B["area_km2_spine"]
B["pct_diff_vs_usgs_area"] = 100 * (B["area_km2_poly"] - B["ref_area_km2"]) / B["ref_area_km2"]
B["polygon_qc"] = np.select(
    [B["ref_area_km2"].isna() | (B["ref_area_km2"] <= 0), B["pct_diff_vs_usgs_area"].abs() <= 10, B["pct_diff_vs_usgs_area"] > 10],
    ["no_reference_area", "area_ok_within_10pct", "poly_too_large"], default="poly_too_small")
B["is_failure_case"] = B["polygon_qc"].isin(["poly_too_large", "poly_too_small"])
B["geom_check"] = np.where(B["spine_vs_poly_pct"].abs() > 1, "poly_vs_spine_area_mismatch_gt1pct", "ok")
B = B.drop(columns=[c for c in ("seg_id",) if c in B.columns])
print("[info] polygons built:", len(B), "| by type:", B["site_type"].value_counts().to_dict(),
      "| invalid catchments repaired:", n_invalid)
print(B["polygon_qc"].value_counts().to_string())

# ---------- static attributes: BasinATLAS lev12 area-weighted overlay (one consistent method for all polygons) ----------
ATTR = ["dor_pc_pva", "ire_pc_sse", "ele_mt_sav", "slp_dg_sav", "gla_pc_sse", "snw_pc_syr", "lka_pc_sse", "for_pc_sse", "prm_pc_sse",
        "pre_mm_syr", "tmp_dc_syr", "pet_mm_syr", "run_mm_syr", "ari_ix_sav", "cmi_ix_syr", "swc_pc_syr", "urb_pc_sse", "kar_pc_sse"]
if paths["atlas"] and not args.no_attrs and len(B):
    at = gpd.read_file(paths["atlas"]); at.columns = [c if c == "geometry" else c.lower() for c in at.columns]
    use = [c for c in ATTR if c in at.columns]
    at = at[use + ["geometry"]].to_crs(AREA_CRS); at["geometry"] = [clean(g) for g in at.geometry]
    ov = gpd.overlay(B[["site_id", "site_type", "geometry"]], at, how="intersection", keep_geom_type=True)
    ov["w"] = ov.geometry.area
    res = []
    for (sidv, st), g in ov.groupby(["site_id", "site_type"]):
        rec = {"site_id": sidv, "site_type": st}
        for c in use:
            m = g[c].notna() & (g["w"] > 0)
            rec[f"ha_{c}"] = np.average(g.loc[m, c], weights=g.loc[m, "w"]) if m.any() else np.nan
        for c in ("dor_pc_pva", "ire_pc_sse"):
            if c in use: rec[f"ha_{c}_max"] = g[c].max()
        res.append(rec)
    R = pd.DataFrame(res)
    B = B.merge(R, on=["site_id", "site_type"], how="left")
    if {"ha_dor_pc_pva", "ha_ire_pc_sse"} <= set(B.columns):
        B["managed_dor_ge5_or_ire_ge2"] = ((B["ha_dor_pc_pva"] >= 5) | (B["ha_ire_pc_sse"] >= 2)).astype("object").where(B["ha_dor_pc_pva"].notna())
        B["managed_any_upstream_dor_ge5_or_ire_ge2"] = ((B["ha_dor_pc_pva_max"] >= 5) | (B["ha_ire_pc_sse_max"] >= 2)).astype("object").where(B["ha_dor_pc_pva_max"].notna())
    B["attr_method"] = "BasinATLAS lev12, area-weighted overlay on these polygons (ha_*_max = max over intersecting sub-basins)"
    print(f"[ok] attributes: {len(use)} fields overlaid")

# ---------- write ----------
B = B.sort_values("area_km2_poly", ascending=False).reset_index(drop=True)    # big first, so small basins draw on top in QGIS
pkg = OUT / "ak_handoff_package.gpkg"
if pkg.exists(): pkg.unlink()
Bo = to_str_dates(B.to_crs(4326).copy())
Bo.drop(columns="geometry").to_csv(OUT / "basins_attributes.csv", index=False)
Bo.to_file(pkg, layer="basins", driver="GPKG")
for name, f in (("usgs_gauges", "usgs_gauges.gpkg"), ("igauges", "igauges.gpkg")):
    if (OUT / f).exists():
        gpd.read_file(OUT / f).to_file(pkg, layer=name, driver="GPKG")
Sp = S[S["site_type"] == "survey_ungauged"]
if len(Sp):
    gpd.GeoDataFrame(Sp, geometry=gpd.points_from_xy(Sp["lon"], Sp["lat"]), crs=4326).to_file(pkg, layer="survey_sites", driver="GPKG")
cout = cats.copy(); cout["area_km2"] = cout.geometry.area / 1e6
cout.to_crs(4326).to_file(pkg, layer="hydrofabric_catchments", driver="GPKG")
if paths["fabric"]:
    import pyogrio
    lyr = [l for l, _ in pyogrio.list_layers(paths["fabric"]) if "nsegment" in l.lower()][0]
    sg = gpd.read_file(paths["fabric"], layer=lyr); scol = best_id_col(sg, spine_ids)
    sg["seg_id"] = pd.to_numeric(sg[scol], errors="coerce")
    sg = sg[sg["seg_id"].isin(spine_ids)][["seg_id", "geometry"]].merge(sp[[sid, tid] + ([aid] if aid else [])].rename(columns={sid: "seg_id", tid: "to_segment"}), on="seg_id")
    sg.to_crs(4326).to_file(pkg, layer="hydrofabric_segments", driver="GPKG")
# ---------- fabric POIs + gauge->POI lines (shows where the fabric put each gauge's outlet) ----------
if paths["fabric"]:
    import pyogrio
    lay = {l.lower(): l for l, _ in pyogrio.list_layers(paths["fabric"])}
    if "poi" in lay:
        poi = gpd.read_file(paths["fabric"], layer=lay["poi"])
        pcol = "segment_id" if "segment_id" in poi.columns else best_id_col(poi, spine_ids)
        poi = poi[pd.to_numeric(poi[pcol], errors="coerce").isin(spine_ids)].copy()
        tcols = [c for c in poi.columns if c.lower().startswith("type_")]
        poi["poi_types"] = poi[tcols].apply(lambda r: ",".join(c[5:] for c in tcols if pd.notna(r[c]) and str(r[c]) not in ("", "0", "nan")), axis=1)
        poi["is_gage_poi"] = poi["type_gages"].notna() if "type_gages" in poi.columns else False
        poi.to_crs(4326).to_file(pkg, layer="hydrofabric_pois", driver="GPKG")
        pa = poi.to_crs(AREA_CRS); lines = []
        if "type_gages" in pa.columns:
            for _, r in S[(S["site_type"] == "usgs_gauge") & S["lat"].notna() & S["lon"].notna()].iterrows():
                hit = pa[pa["type_gages"].astype(str).str.contains(str(r["site_id"]), regex=False)]
                if len(hit) == 0: continue
                h = hit.iloc[0]
                gp = gpd.GeoSeries([shapely.geometry.Point(r["lon"], r["lat"])], crs=4326).to_crs(AREA_CRS).iloc[0]
                lines.append(dict(site_id=r["site_id"], poi_segment_id=int(h[pcol]), dist_gauge_to_poi_m=gp.distance(h.geometry),
                                  poi_types=h["poi_types"], model_role=r.get("model_role"), exclusion_reason=r.get("exclusion_reason"),
                                  geometry=shapely.geometry.LineString([gp, h.geometry])))
        if lines:
            gpd.GeoDataFrame(lines, crs=AREA_CRS).to_crs(4326).to_file(pkg, layer="gauge_to_poi_lines", driver="GPKG")
        print(f"[ok] POI layers written: {len(poi)} POIs, {len(lines)} gauge->POI lines")
print(f"[done] {pkg}\n       layers: {[l for l, _ in __import__('pyogrio').list_layers(pkg)]}")
