"""Step 7 - compare OUR gauge polygons with USGS-published gauge basins (Alaska Science Center shapefile).

    python 07_compare_usgs_reference_basins.py
    python 07_compare_usgs_reference_basins.py --zip /path/to/other.zip --id-field SITE_NO

1. Unzips the file, prints what is inside (layers, CRS, fields, first rows) and works out which field holds the USGS site
   number by matching it against OUR gauges. If fewer than ~10 match it stops and tells you - that means it is the wrong file.
2. Per gauge: reference area, our area, IoU, how much of OUR polygon lies outside the USGS basin (excess) and how much of the
   USGS basin we miss, plus reference-vs-NWIS area. Keeps the BAD ones, labelled.
3. Adds a `usgs_reference_basins` layer to ak_handoff_package.gpkg for mapping.
Output: OUT/basin_vs_usgs_reference.csv, OUT/usgs_ref_basins/ (unzipped), and the new gpkg layer.
"""
import argparse, zipfile
import numpy as np, pandas as pd, geopandas as gpd, shapely
from akh_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--zip", default=str(REPO / "data/spatial/USGS_AK_GageBasinDA_SFR2020.zip"))
ap.add_argument("--id-field", help="force the field holding the USGS site number")
args = ap.parse_args()
AREA_CRS = "EPSG:3338"; pkg = OUT / "ak_handoff_package.gpkg"
zp = Path(args.zip)
if not zp.exists(): sys.exit(f"[ERROR] {zp} not found")
dest = OUT / "usgs_ref_basins"; dest.mkdir(exist_ok=True)
with zipfile.ZipFile(zp) as z:
    names = z.namelist(); z.extractall(dest)
print(f"[info] {zp.name}: {len(names)} members")
for n in names[:40]: print("   ", n)

# ---------- find vector datasets ----------
cands = sorted(list(dest.rglob("*.shp")) + list(dest.rglob("*.gpkg")) + list(dest.rglob("*.geojson")) + [p for p in dest.rglob("*.gdb") if p.is_dir()])
if not cands: sys.exit("[ERROR] no .shp/.gpkg/.geojson/.gdb found in the zip")
ours = gpd.read_file(pkg, layer="basins").to_crs(AREA_CRS)
ours = ours[ours["site_type"] == "usgs_gauge"].copy()
our_sites = set(ours["site_id"].astype(str))
ug = pd.read_csv(OUT / "usgs_gauges.csv", dtype={"site_no": str})
nwis = {}
for c in ("nwis_area_km2", "nwis_da_km2_current"):
    if c in ug.columns:
        for s, v in zip(ug["site_no"], ug[c]):
            if pd.notna(v) and s not in nwis: nwis[s] = float(v)

best = None
for f in cands:
    layers = [None]
    if f.suffix == ".gdb" or f.suffix == ".gpkg":
        import pyogrio; layers = [l for l, g in pyogrio.list_layers(f)]
    for lyr in layers:
        try: d = gpd.read_file(f, layer=lyr) if lyr else gpd.read_file(f)
        except Exception as e: print(f"[warn] could not read {f.name}/{lyr}: {e.__class__.__name__}"); continue
        if not len(d) or not d.geometry.geom_type.astype(str).str.contains("Polygon").any(): continue
        print(f"\n=== {f.name}{'/' + lyr if lyr else ''}: {len(d)} features, crs={d.crs}, geom={d.geometry.geom_type.value_counts().to_dict()}")
        print("fields:", ", ".join(f"{c}[{t}]" for c, t in d.drop(columns='geometry').dtypes.items()))
        with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 30):
            print(d.drop(columns="geometry").head(3).to_string())
        scores = {}
        for c in d.columns:
            if c == "geometry": continue
            ids = d[c].map(norm_site).dropna()
            scores[c] = int(ids.isin(our_sites).sum())
        idc = args.id_field or (max(scores, key=scores.get) if scores else None)
        n = scores.get(idc, 0) if idc else 0
        print(f"site-id field: '{idc}' matches {n} of our {len(our_sites)} gauges")
        if best is None or n > best[0]: best = (n, f, lyr, idc, d)
need = min(10, max(1, int(0.2 * len(our_sites))))
if best is None or best[0] < need:
    sys.exit(f"\n[STOP] best site-id match is only {best[0] if best else 0} gauges - this is probably not the right file, or the id field is\n"
             "named oddly. Paste the printout above to Claude (or rerun with --id-field NAME).")
n, f, lyr, idc, R = best
print(f"\n[ok] using {f.name}{'/' + lyr if lyr else ''}, id field '{idc}', {n} matches")
if R.crs is None: print("[WARN] no CRS in the file; assuming EPSG:4326"); R = R.set_crs(4326)
R = R.to_crs(AREA_CRS); R["site_no"] = R[idc].map(norm_site); R = R.dropna(subset=["site_no"])
R["geometry"] = [shapely.make_valid(g) for g in R.geometry]; R["ref_area_km2"] = R.geometry.area / 1e6
R = R[R["site_no"].isin(our_sites)].copy()

# ---------- compare ----------
ours_i = ours.set_index("site_id")
rows = []
for site, grp in R.groupby("site_no"):
    o = ours_i.loc[site]; og = o.geometry; oa = og.area / 1e6; recs = []
    for _, r in grp.iterrows():
        inter = og.intersection(r.geometry).area / 1e6; union = og.union(r.geometry).area / 1e6
        recs.append(dict(site_no=site, n_ref_polygons=len(grp), our_area_km2=oa, ref_area_km2=r["ref_area_km2"], iou=inter / union if union else np.nan,
                         excess_km2=(og.difference(r.geometry)).area / 1e6, missing_km2=(r.geometry.difference(og)).area / 1e6, _idx=r.name))
    rows.append(max(recs, key=lambda d: d["iou"]))   # alternate-condition basins: keep the best-matching one
C = pd.DataFrame(rows)
C["our_vs_ref_area_pct"] = 100 * (C["our_area_km2"] - C["ref_area_km2"]) / C["ref_area_km2"]
C["excess_pct_of_ours"] = 100 * C["excess_km2"] / C["our_area_km2"]; C["missing_pct_of_ref"] = 100 * C["missing_km2"] / C["ref_area_km2"]
C["nwis_area_km2"] = C["site_no"].map(nwis); C["ref_vs_nwis_area_pct"] = 100 * (C["ref_area_km2"] - C["nwis_area_km2"]) / C["nwis_area_km2"]
C["overlap_tier"] = np.select([C["iou"] >= 0.9, C["iou"] >= 0.7, C["iou"] >= 0.4], ["iou>=0.9 good", "iou 0.7-0.9 fair", "iou 0.4-0.7 poor"], default="iou<0.4 failed")
keep = [c for c in ("model_role", "exclusion_reason_all", "area_qc_flag", "regime", "subregime") if c in ug.columns]
C = C.merge(ug[["site_no"] + keep], on="site_no", how="left").drop(columns="_idx").sort_values("iou")
C.to_csv(OUT / "basin_vs_usgs_reference.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(f"\n[ok] compared {len(C)} gauges (of {len(our_sites)} with our polygons; {len(our_sites) - len(C)} have no USGS reference polygon)")
    print(C["overlap_tier"].value_counts().to_string())
    if "model_role" in C: print(pd.crosstab(C["overlap_tier"], C["model_role"]).to_string())
    print("\nworst 12 by IoU:"); print(C.head(12)[["site_no", "our_area_km2", "ref_area_km2", "iou", "excess_pct_of_ours", "missing_pct_of_ref", "ref_vs_nwis_area_pct"]].round(2).to_string(index=False))
Rk = R.loc[R["site_no"].isin(C["site_no"])].copy()
Rk[["site_no", "ref_area_km2", "geometry"]].to_crs(4326).to_file(pkg, layer="usgs_reference_basins", driver="GPKG")
print(f"[done] CSV: {OUT/'basin_vs_usgs_reference.csv'} | layer 'usgs_reference_basins' added to {pkg.name}")
