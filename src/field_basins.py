#!/usr/bin/env python
"""field_basins.py -- basin polygons for the field sites (step 2).

Same recipe as notebook 03: outlet segment -> walk upstream over the routing table -> dissolve the catchments.
Ungauged sites have no NWIS area to check against, so polygon rule v1 cannot apply. PROPOSED ungauged branch:
the site sits somewhere inside its outlet catchment, so the true basin is between
   area_min = everything upstream of the outlet catchment, and   area_max = that plus the whole outlet catchment.
local_share = (area_max - area_min) / area_max is therefore the most the polygon can overstate the basin (given the
right segment and correct fabric boundaries).
   ok <= 10% (same tolerance as rule v1) | flag 10-25% | redelineate > 25% (needs a DEM or StreamStats polygon)
If ref_area_km2 is given, rule v1's 10% test is used instead. A site is also flagged when the point is > 500 m from
the segment, or when the nearest segment is not the one whose catchment contains the point (tributary mix-up).

Runs on NHM_19 (the fabric the model uses) and, if Reference_19.gpkg is found, on that finer source fabric too, and
uses it only where NHM_19 does not give an ok basin. A point > 1 km from a segment gets no basin from that fabric,
and two fabrics that disagree by more than a factor of 2 are flagged (usually the wrong stream). Polygons you draw yourself go in data/field2026/manual_polygons.gpkg
(column `folder`) and win over both.

  python src/field_basins.py      # -> data/field2026/field_basins.gpkg, field_basins.csv, maps/*.png
"""
import argparse
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

H = Path("/uufs/chpc.utah.edu/common/home")
AEA = "EPSG:3338"


def find(name, extra=()):
    for r in [*extra, H / "johnsonrc-group2/alaska_spatial", H / "johnsonrc-group1/alaska_spatial"]:
        hit = sorted(p for p in Path(r).rglob("*.gpkg") if p.name.lower() == name.lower()) if Path(r).is_dir() else []
        if hit:
            return hit[0]
    return None


def clean(g):
    g = shapely.make_valid(g)
    if g.geom_type == "GeometryCollection":
        g = shapely.union_all([p for p in g.geoms if "Polygon" in p.geom_type])
    return g


def idcol(df, ids, what):
    best = max(((c, pd.to_numeric(df[c], errors="coerce").dropna().astype("int64").isin(ids).sum())
                for c in df.columns if c != "geometry"), key=lambda x: x[1])
    if best[1] < 0.5 * min(len(ids), len(df)):
        raise SystemExit(f"cannot find the id column of {what}: best {best}")
    return best[0]


class Fabric:
    def __init__(self, name, route, lines, cats):
        """route: DataFrame [id, to]; lines and cats: GeoDataFrames [id, geometry] in AEA."""
        self.name, self.lines, self.cats = name, lines.reset_index(drop=True), cats.reset_index(drop=True)
        self.geom = dict(zip(self.cats.id, self.cats.geometry))
        self.up = defaultdict(list)
        for i, t in zip(route.id, route.to):
            self.up[t].append(i)

    def upstream(self, s):
        seen, stack = set(), [s]
        while stack:
            x = stack.pop()
            if x not in seen:
                seen.add(x); stack += self.up.get(x, [])
        return seen

    def delineate(self, pt, seg=None):
        d = self.lines.distance(pt)
        near = int(self.lines.id[d.idxmin()])
        hit = self.cats[self.cats.contains(pt)]
        inside = int(hit.id.iloc[0]) if len(hit) else -1
        s = int(seg) if seg is not None else near
        up = self.upstream(s)
        miss = [x for x in up if x not in self.geom]
        if s not in self.geom:
            return dict(fabric=self.name, seg_id=s, verdict="no catchment for segment")
        g = clean(shapely.union_all([clean(self.geom[x]) for x in up if x in self.geom]))
        a, loc = g.area / 1e6, self.geom[s].area / 1e6
        sd = float(self.lines[self.lines.id == s].distance(pt).min())
        why = [w for w, c in [("snap>500m", sd > 500), (f"point is in catchment {inside}, not {s}", inside != s and seg is None),
                              (f"{len(miss)} upstream catchments missing", bool(miss))] if c]
        return dict(fabric=self.name, seg_id=s, snap_m=sd, n_units=len(up), area_max_km2=a, area_min_km2=a - loc,
                    local_share=loc / a, warn="; ".join(why), geometry=g)


def load_nhm(a):
    sp = pd.read_parquet(a.spine)
    r = pd.DataFrame({"id": sp.seg_id.astype("int64"), "to": pd.to_numeric(sp.to_segment, errors="coerce").fillna(0).astype("int64")})
    ids = set(r.id)
    c = gpd.read_file(a.cats).to_crs(AEA); c["id"] = pd.to_numeric(c[idcol(c, ids, a.cats)]).astype("int64")
    c = c.dissolve("id", as_index=False)[["id", "geometry"]] if c.id.duplicated().any() else c[["id", "geometry"]]
    lyr = next(x for x, _ in pyogrio.list_layers(a.nhm) if "nsegment" in x.lower())
    s = gpd.read_file(a.nhm, layer=lyr).to_crs(AEA); k = idcol(s, ids, lyr)
    s["id"] = pd.to_numeric(s[k], errors="coerce").fillna(-1).astype("int64")
    return Fabric("NHM_19", r, s[s.id.isin(ids)][["id", "geometry"]], c)


def load_ref(path, bbox):
    L = {x.lower(): x for x, _ in pyogrio.list_layers(path)}
    fl = next(v for k, v in L.items() if "flowline" in k); ct = next(v for k, v in L.items() if "reference_catch" in k)
    route = pyogrio.read_dataframe(path, layer=fl, read_geometry=False); low = {c.lower(): c for c in route.columns}
    r = pd.DataFrame({"id": route[low["comid"]].astype("int64"),
                      "to": pd.to_numeric(route[low["tocomid"]], errors="coerce").fillna(0).astype("int64")})
    f = gpd.read_file(path, layer=fl, bbox=bbox).to_crs(AEA); f["id"] = f[low["comid"]].astype("int64")
    c = gpd.read_file(path, layer=ct).to_crs(AEA)
    c["id"] = pd.to_numeric(c[idcol(c, set(r.id), ct)]).astype("int64")
    return Fabric("Reference_19", r, f[["id", "geometry"]], c[["id", "geometry"]])


def verdict(x, ref):
    if "geometry" not in x:
        return x.get("verdict", "failed")
    if x["snap_m"] > 1000:
        x.pop("geometry")
        return "no segment within 1 km"
    if pd.notna(ref):
        dev = abs(x["area_max_km2"] / ref - 1)
        return "ok" if dev <= 0.10 else "redelineate"
    v = "ok" if x["local_share"] <= 0.10 else "flag" if x["local_share"] <= 0.25 else "redelineate"
    return "flag" if v == "ok" and x["warn"] else v


def fold_of(up_and_down, folds):
    """Spatial fold holding out this river system, via modelled gauges up- or downstream of the site."""
    f = {folds[g] for g in up_and_down if g in folds}
    return f.pop() if len(f) == 1 else ("mixed:" + ",".join(sorted(f)) if f else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/field2026")
    ap.add_argument("--spine", default="data/spatial/nhm_upstream_accumulation.parquet")
    ap.add_argument("--cats", default="data/spatial/core_domain_catchments.gpkg")
    ap.add_argument("--area-qc", default="data/spatial/gauge_area_qc.parquet")
    ap.add_argument("--folds", default="configs/folds_v4/spatial5")
    ap.add_argument("--nhm", default=None)
    ap.add_argument("--reference", default=None, help="Reference_19.gpkg; 'none' to skip")
    a = ap.parse_args()
    D = Path(a.dir)
    a.nhm = a.nhm or find("NHM_19.gpkg")
    if not a.nhm:
        raise SystemExit("NHM_19.gpkg not found; pass --nhm")
    ref = None if a.reference == "none" else (a.reference or find("Reference_19.gpkg"))
    P = pd.read_csv(D / "field_points.csv")
    P = P[~P.basin_id.str.startswith("akmaritime_") & P.lat.notna()].reset_index(drop=True)
    pts = gpd.GeoSeries(gpd.points_from_xy(P.lon, P.lat), crs=4326)
    pa = pts.to_crs(AEA)
    fabs = [load_nhm(a)]
    print(f"NHM_19: {len(fabs[0].cats)} catchments")
    if ref:
        b = pts.total_bounds
        fabs.append(load_ref(ref, gpd.GeoSeries([shapely.box(b[0] - .3, b[1] - .2, b[2] + .3, b[3] + .2)], crs=4326)))
        print(f"Reference_19: {len(fabs[1].cats)} catchments ({ref})")
    else:
        print("Reference_19.gpkg not found: using NHM_19 only. The finer fabric matters for the small creeks.")
    mp = D / "manual_polygons.gpkg"
    man = gpd.read_file(mp).to_crs(AEA).set_index("folder") if mp.exists() else None

    dp = D / "dem_polygons.gpkg"
    dem = gpd.read_file(dp).to_crs(AEA).set_index("folder") if dp.exists() else None
    if dem is not None:
        dem = dem[dem.role == "redone"]
    q = pd.read_parquet(a.area_qc); q["g"] = q.usgs_site_no.astype(str)
    folds = {}
    for f in Path(a.folds).glob("test_*.txt"):
        for x in f.read_text().split():
            folds[x.split("_")[-1]] = f.stem[5:]
    nhm = fabs[0]
    rows = []
    for i, r in P.iterrows():
        c = [f.delineate(pa[i], r.seg_id if f is nhm and pd.notna(r.get("seg_id")) else None) for f in fabs]
        for x in c:
            x["verdict"] = verdict(x, r.ref_area_km2)
        rank = {"ok": 0, "flag": 1, "redelineate": 2}
        best = min(c, key=lambda x: rank.get(x["verdict"], 9))      # ties keep NHM_19, the model's fabric
        two = [x["area_max_km2"] for x in c if "geometry" in x]
        if len(two) == 2 and max(two) > 2 * min(two):
            best["warn"] = "; ".join(filter(None, [best["warn"], f"fabrics disagree: {two[0]:.0f} vs {two[1]:.0f} km2"]))
            best["verdict"] = "flag" if best["verdict"] == "ok" else best["verdict"]
        if "geometry" not in best:
            best = dict(fabric="", seg_id=best["seg_id"], snap_m=best.get("snap_m"), warn="", verdict=best["verdict"], geometry=None)
        nhm_only = {"nhm_verdict": best["verdict"], "nhm_local_share": best.get("local_share"), "nhm_snap_m": c[0].get("snap_m"),
                    "nhm_area_min_km2": best.get("area_min_km2"), "nhm_area_max_km2": best.get("area_max_km2")}
        if dem is not None and r.folder in dem.index:
            w = dem.loc[r.folder]
            best = dict(fabric="GLO-30 DEM", seg_id=c[0]["seg_id"], snap_m=w.snap_m, area_max_km2=w.area_km2, area_min_km2=w.area_km2,
                        local_share=0.0, warn=w.warn or "", verdict=w.status, geometry=w.geometry)
        if man is not None and r.folder in man.index:
            g = clean(man.loc[r.folder].geometry); A = g.area / 1e6
            best = dict(fabric="manual", seg_id=c[0]["seg_id"], area_max_km2=A, area_min_km2=A, local_share=0.0, warn="",
                        verdict="ok", geometry=g)
        # gauges on the same river (NHM routing), for the held-out fold
        s = c[0]["seg_id"]; up = nhm.upstream(s)
        rel = [] if c[0].get("snap_m", 9e9) > 1000 else [g for g, z in zip(q.g, q.seg_id) if pd.notna(z) and (int(z) in up or s in nhm.upstream(int(z)))]
        alt = [x for x in c if x is not best and "geometry" in x]
        rows.append({**r[["folder", "basin_id", "lat", "lon", "source"]], **best, **nhm_only,
                     "area_other_fabric_km2": alt[0]["area_max_km2"] if alt else np.nan,
                     "same_river_gauges": " ".join(rel), "sp5_fold": fold_of(rel, folds)})
    B = gpd.GeoDataFrame(rows, geometry="geometry", crs=AEA)
    for k in ("area_max_km2", "area_min_km2", "local_share"):
        if k not in B:
            B[k] = np.nan
    B["area_km2"] = B.area_max_km2
    (D / "field_basins.gpkg").unlink(missing_ok=True)
    B.to_file(D / "field_basins.gpkg", layer="field_basins")
    B.drop(columns="geometry").to_csv(D / "field_basins.csv", index=False)
    show = ["folder", "fabric", "snap_m", "area_min_km2", "area_max_km2", "area_other_fabric_km2", "local_share", "sp5_fold", "verdict", "warn"]
    with pd.option_context("display.width", 230, "display.max_colwidth", 60):
        print(B[show].round(2).to_string(index=False))
    print("\n" + B.verdict.value_counts().to_string())

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    (D / "maps").mkdir(exist_ok=True)
    for i, r in B.iterrows():
        if r.geometry is None:
            continue
        fig, ax = plt.subplots(1, 2, figsize=(11, 5))
        for k, w in enumerate([None, 3000]):
            gpd.GeoSeries([r.geometry], crs=AEA).plot(ax=ax[k], fc="#cfe0ec", ec="#2a6f97", lw=1.2)
            x, y = pa[i].x, pa[i].y
            box = shapely.box(*r.geometry.bounds) if w is None else shapely.box(x - w, y - w, x + w, y + w)
            ln = nhm.lines[nhm.lines.intersects(box)]
            if len(ln):
                ln.plot(ax=ax[k], color="#1f4fff", lw=0.8)
            ax[k].plot(x, y, "*", color="#c4561d", ms=13)
            if w:
                ax[k].set_xlim(x - w, x + w); ax[k].set_ylim(y - w, y + w)
            ax[k].set_axis_off(); ax[k].set_title("whole basin" if w is None else "outlet, 6 km window")
        fig.suptitle(f"{r.folder}: {r.area_km2:.0f} km² ({r.fabric}), {r.verdict}. {r.warn}", fontsize=10)
        fig.savefig(D / "maps" / f"{r.basin_id}.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {D}/field_basins.gpkg, field_basins.csv, maps/. Look at every map before step 3.")


if __name__ == "__main__":
    main()
