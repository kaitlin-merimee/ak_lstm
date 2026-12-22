#!/usr/bin/env python
"""leak_check.py - is any donor gauge inside (upstream of) or right next to an evaluation basin?

Strict version of the Sep-8 check (which tested donor outlets against the maritime domain outline only).
For every donor in the training list with coordinates:
  A. fabric basins : donor outlet -> fabric catchment -> is that catchment upstream of an eval gauge's segment?
                     (routing spine walked upstream from each eval gauge; no polygons dissolved)
  B. USGS-reference polygons : donor outlet inside a reference polygon of an eval gauge?
  C. proximity : donor outlet within --near-km of an eval gauge point (same reach under another id)
Also reports donors WITHOUT coordinates (they cannot be tested) and, per eval gauge, how much of its
upstream network has catchment geometry in the files given (low coverage = check A is blind there).
Read-only on inputs. Writes <out>/leak_hits.csv, donors_no_coords.csv, gauge_coverage.csv.
"""
import argparse, glob, os, re, sys
import numpy as np
import pandas as pd
import geopandas as gpd

ap = argparse.ArgumentParser()
ap.add_argument("--caravan", default="/uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN/caravan_unified")
ap.add_argument("--donors", default="data/basin_lists/v3b/donors_train_v3b.txt")
ap.add_argument("--assign", default="data/protocol/basin_assignments_v4.csv")
ap.add_argument("--qc", default="data/spatial/gauge_area_qc.parquet")
ap.add_argument("--spine", default="data/spatial/nhm_upstream_accumulation.parquet")
ap.add_argument("--catch", nargs="+", default=["data/spatial/core_domain_catchments.gpkg",
                                               "data/spatial/interior_catchments_subset.gpkg"])
ap.add_argument("--ref", default="data/spatial/usgs_ref_polygons_v1.gpkg")
ap.add_argument("--gauge-points", default="data/spatial/gauge_inventory_combined.gpkg")
ap.add_argument("--extra-coords", default=None, help="csv/parquet with id, lat, lon for donors lacking Caravan coordinates")
ap.add_argument("--bbox", nargs=4, type=float, default=[48, 72, -180, -115], metavar=("LAT0", "LAT1", "LON0", "LON1"))
ap.add_argument("--near-km", type=float, default=5.0)
ap.add_argument("--out", default="results/leak_check")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
digits = lambda s: re.sub(r"^[^0-9]*", "", str(s)).strip()
def col(df, pat, what):
    c = [c for c in df.columns if re.search(pat, c, re.I)]
    if not c:
        sys.exit(f"ERROR: no {what} column (pattern {pat}) in {list(df.columns)}")
    return c[0]
def show(name, df):
    print(f"[schema] {name}: {len(df)} rows; columns {list(df.columns)[:25]}")

# ---- donors and their coordinates
donors = [l.strip() for l in open(a.donors) if l.strip()]
print(f"donors in {a.donors}: {len(donors)}")
parts = []
for f in sorted(glob.glob(os.path.join(a.caravan, "attributes", "*", "attributes_other_*.csv"))):
    d = pd.read_csv(f, dtype=str)
    parts.append(pd.DataFrame({"id": d[col(d, r"^gauge_id$|^basin", "id")], "lat": d[col(d, r"lat", "lat")].astype(float),
                               "lon": d[col(d, r"lon", "lon")].astype(float)}))
xy = pd.concat(parts, ignore_index=True)
if a.extra_coords:
    e = pd.read_parquet(a.extra_coords) if a.extra_coords.endswith(".parquet") else pd.read_csv(a.extra_coords, dtype=str)
    show("extra coords", e)
    xy = pd.concat([xy, pd.DataFrame({"id": e[col(e, r"basin|gauge_id|site|^id$", "id")].astype(str),
                                      "lat": e[col(e, r"lat", "lat")].astype(float), "lon": e[col(e, r"lon", "lon")].astype(float)})])
xy = xy.drop_duplicates("id").set_index("id")
key = {i: i for i in xy.index}; key.update({i.lower(): i for i in xy.index}); key.update({digits(i): i for i in xy.index if digits(i)})
def find(d):
    # Alaska donors (ak*) may be listed by bare USGS site number in --extra-coords
    return key.get(d) or key.get(d.lower()) or (key.get(digits(d)) if d.lower().startswith('ak') else None)
have = {d: find(d) for d in donors}
miss = [d for d, k in have.items() if k is None]
pd.DataFrame({"donor": miss}).to_csv(os.path.join(a.out, "donors_no_coords.csv"), index=False)
print(f"donors with coordinates: {len(donors) - len(miss)}; WITHOUT (untestable): {len(miss)} "
      f"by prefix {pd.Series([re.split(r'_', m)[0] for m in miss]).value_counts().to_dict() if miss else {}}")
D = pd.DataFrame({"donor": [d for d in donors if have[d]]})
D["lat"] = [xy.loc[have[d], "lat"] for d in D["donor"]]; D["lon"] = [xy.loc[have[d], "lon"] for d in D["donor"]]
la0, la1, lo0, lo1 = a.bbox
D = D[D["lat"].between(la0, la1) & D["lon"].between(lo0, lo1)]
print(f"donors inside the search box (lat {la0}..{la1}, lon {lo0}..{lo1}): {len(D)} "
      f"by prefix {D['donor'].str.split('_').str[0].value_counts().to_dict()}")
P = gpd.GeoDataFrame(D, geometry=gpd.points_from_xy(D["lon"], D["lat"]), crs=4326)

# ---- evaluation gauges and their segments
asg = pd.read_csv(a.assign, dtype=str); show("assignments", asg)
ev = sorted(set(asg[col(asg, r"basin_id|gauge_id|site", "gauge id")].map(digits)))
qc = pd.read_parquet(a.qc); show("gauge_area_qc", qc)
qc["site"] = qc[col(qc, r"site_no|site|gauge", "site")].map(digits)
segc = col(qc, r"^seg_id$|seg", "segment")
g2s = qc.dropna(subset=[segc]).drop_duplicates("site").set_index("site")[segc].astype("int64").to_dict()
sp = pd.read_parquet(a.spine); show("spine", sp)
sc, tc = col(sp, r"^seg_id$", "seg_id"), col(sp, r"to_seg", "to_segment")
up = {}
for s, t in zip(sp[sc].astype("int64"), sp[tc].fillna(-1).astype("int64")):
    up.setdefault(t, []).append(s)
def upstream(seg):
    seen, stack = {seg}, [seg]
    while stack:
        for u in up.get(stack.pop(), []):
            if u not in seen:
                seen.add(u); stack.append(u)
    return seen
print(f"evaluation gauges: {len(ev)}; with a fabric segment: {sum(g in g2s for g in ev)}")

hits = []
# ---- A. fabric catchments
cats = []
for f in a.catch:
    if not os.path.exists(f):
        print(f"WARNING: {f} not found - skipped"); continue
    c = gpd.read_file(f); show(os.path.basename(f), c.drop(columns="geometry"))
    idc = col(c, r"^cat_id$|^seg_id$|hru_segment|^id$", "catchment id")
    cats.append(c[[idc, "geometry"]].rename(columns={idc: "cat"}).to_crs(4326))
if cats:
    C = pd.concat(cats, ignore_index=True); C["cat"] = C["cat"].astype("int64")
    have_geom = set(C["cat"])
    j = gpd.sjoin(P, C, predicate="within", how="inner").drop_duplicates("donor")
    d2c = j.set_index("donor")["cat"].to_dict()
    print(f"A. donors falling in a fabric catchment: {len(d2c)}")
    cov = []
    for g in ev:
        if g not in g2s:
            cov.append(dict(gauge=g, seg=np.nan, n_up=0, frac_with_geometry=np.nan)); continue
        U = upstream(g2s[g])
        cov.append(dict(gauge=g, seg=g2s[g], n_up=len(U), frac_with_geometry=len(U & have_geom) / len(U)))
        for d, c in d2c.items():
            if c in U:
                hits.append(dict(donor=d, gauge=g, test="A_inside_fabric_basin", detail=f"catchment {c}", km=np.nan))
    cov = pd.DataFrame(cov); cov.to_csv(os.path.join(a.out, "gauge_coverage.csv"), index=False)
    low = cov[cov["frac_with_geometry"] < 0.95]
    print(f"   eval gauges whose upstream network is <95% covered by the catchment files: {len(low)}")
    if len(low):
        print(low.round(2).to_string(index=False))

# ---- B. USGS reference polygons
if os.path.exists(a.ref):
    R = gpd.read_file(a.ref); show(os.path.basename(a.ref), R.drop(columns="geometry"))
    sc2 = col(R, r"site|gage|gauge|station|basin", "site id")
    R["site"] = R[sc2].map(digits)
    j = gpd.sjoin(P, R[["site", "geometry"]].to_crs(4326), predicate="within", how="inner")
    print(f"B. reference polygons: {len(R)} ({R['site'].isin(ev).sum()} are eval gauges); donor-in-polygon pairs: {len(j)}")
    for d, s in zip(j["donor"], j["site"]):
        hits.append(dict(donor=d, gauge=s, test="B_inside_ref_polygon", detail="eval gauge" if s in ev else "not an eval gauge", km=np.nan))
else:
    print(f"WARNING: {a.ref} not found - test B skipped")

# ---- C. proximity to eval gauge points
if os.path.exists(a.gauge_points):
    G = gpd.read_file(a.gauge_points); show(os.path.basename(a.gauge_points), G.drop(columns="geometry"))
    G["site"] = G[col(G, r"site_no|site|gauge", "site")].map(digits)
    G = G[G["site"].isin(ev)].drop_duplicates("site")
    j = gpd.sjoin_nearest(P.to_crs(3338), G[["site", "geometry"]].to_crs(3338), max_distance=a.near_km * 1000, distance_col="m")
    print(f"C. eval gauge points: {len(G)}; donors within {a.near_km} km of one: {len(j)}")
    for d, s, m in zip(j["donor"], j["site"], j["m"]):
        hits.append(dict(donor=d, gauge=s, test="C_near_gauge", detail="", km=round(m / 1000, 2)))
else:
    print(f"WARNING: {a.gauge_points} not found - test C skipped")

H = pd.DataFrame(hits, columns=["donor", "gauge", "test", "detail", "km"])
H.to_csv(os.path.join(a.out, "leak_hits.csv"), index=False)
print(f"\n===== RESULT: {H['donor'].nunique()} donors flagged, {H['gauge'].nunique()} eval gauges affected =====")
if len(H):
    pd.set_option("display.width", 200, "display.max_rows", 500)
    print(H.sort_values(["gauge", "test"]).to_string(index=False))
print(f"wrote {a.out}/leak_hits.csv, donors_no_coords.csv, gauge_coverage.csv")
