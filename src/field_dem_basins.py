#!/usr/bin/env python
"""field_dem_basins.py -- DEM basins for field sites the hydrofabric cannot resolve (between steps 2 and 3).

Copernicus GLO-30 (30 m, public AWS bucket) -> EPSG:3338 -> depressions filled, D8 flow directions (steepest descent) -> outlet
snapped to the largest stream within 100 m of the ADCP GPS point -> basin polygon.
Redone: every site in field_basins.csv that is not `ok` because of its size (local_share > 10%), distance from a segment
(> 500 m), or having no segment. VALIDATION: the sites the fabric resolves tightly (local_share <= 10%, < 800 km2) are
delineated too, and compared with the fabric area. If those disagree, do not trust the others.
Flags: another, much larger stream within 200 m; area outside the fabric's own min-max range; ADCP runoff
(Q / area) outside 0.3-80 mm/day, which usually means the wrong stream.

  python src/field_dem_basins.py     # -> data/field2026/dem_polygons.gpkg, dem_basins.csv, maps_dem/*.png
Then rerun field_basins.py, which uses these polygons for the redone sites.
"""
import argparse
import os
import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyflwdir
import rasterio
from rasterio import features, fill, warp
from rasterio.transform import from_origin
from shapely.geometry import shape
from shapely.ops import unary_union

URL = "https://copernicus-dem-30m.s3.amazonaws.com/"
AEA, RES, ND = "EPSG:3338", 30.0, -9999.0


def tname(la, lo):
    return f"Copernicus_DSM_COG_10_{'N' if la >= 0 else 'S'}{abs(la):02d}_00_{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM"


def get(name, dest):
    if not dest.exists():
        tmp = dest.with_name(f"{dest.name}.{os.getpid()}.part")
        urllib.request.urlretrieve(URL + name, tmp)
        tmp.rename(dest)
    return dest


def dem_window(x, y, r, cache):
    """GLO-30 in a (2r x 2r) EPSG:3338 window. A tile missing from the bucket's own list is sea; one that is on the list
    but cannot be downloaded raises, so a network failure can never look like ocean."""
    n = int(2 * r / RES)
    tf = from_origin(x - r, y + r, RES, RES)
    listed = set(get("tileList.txt", cache / "tileList.txt").read_text().split())
    rr, cc = np.mgrid[0:n, 0:n]
    lon, lat = warp.transform(AEA, "EPSG:4326", (x - r + (cc.ravel() + .5) * RES), (y + r - (rr.ravel() + .5) * RES))
    lon, lat = np.array(lon), np.array(lat)
    fl, ff = np.floor(lat).astype(int), np.floor(lon).astype(int)
    z = np.full((n, n), np.nan, "f4"); land = np.zeros(n * n, bool)
    for la, lo in sorted(set(zip(fl.tolist(), ff.tolist()))):
        t = tname(la, lo)
        if t not in listed:
            continue
        land |= (fl == la) & (ff == lo)
        with rasterio.open(get(f"{t}/{t}.tif", cache / f"{t}.tif")) as s:
            p = np.full((n, n), np.nan, "f4")
            warp.reproject(rasterio.band(s, 1), p, dst_transform=tf, dst_crs=AEA, dst_nodata=np.nan, resampling=warp.Resampling.bilinear)
        z = np.where(np.isfinite(z), z, p)
    land = land.reshape(n, n)
    gap = land & ~np.isfinite(z)
    if gap.any():
        z = fill.fillnodata(np.nan_to_num(z), mask=np.isfinite(z).astype("uint8"), max_search_distance=5)
    z = np.where(land & (z != 0), z, ND).astype("f4")
    return z, tf


def flow(z, tf):
    """Steepest-descent D8 on the depression-filled DEM. pyflwdir's own directions follow the flood order (lowest
    neighbour, not steepest), which skews flow diagonally and lost 15% of a test basin; they are used only on flats."""
    filled, d8 = pyflwdir.dem.fill_depressions(z, nodata=ND)
    n, m = z.shape
    pad = np.full((n + 2, m + 2), np.nan); pad[1:-1, 1:-1] = np.where(z == ND, np.nan, filled)
    best, code = np.zeros((n, m)), d8.copy()
    for c, (di, dj) in {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}.items():
        g = (pad[1:-1, 1:-1] - pad[1 + di:n + 1 + di, 1 + dj:m + 1 + dj]) / np.hypot(di, dj)
        b = np.nan_to_num(g, nan=-1) > best + 1e-9
        best[b] = g[b]; code[b] = c
    code[d8 == 0] = 0                              # keep outlets (window edge, coast)
    return pyflwdir.from_array(code.astype("uint8"), ftype="d8", transform=tf, latlon=False)


def delineate(x, y, r, cache):
    for _ in range(7):
        z, tf = dem_window(x, y, r, cache)
        n = z.shape[0]
        f = flow(z, tf)
        up = f.upstream_area(unit="km2")
        rr, cc = np.mgrid[0:n, 0:n]
        d = np.hypot((cc + .5) * RES - r, (rr + .5) * RES - r)
        A, at = {}, {}
        for q in (100, 200, 400):
            u = np.where((d <= q) & (z != ND), up, -1)
            at[q] = np.unravel_index(u.argmax(), u.shape); A[q] = float(u.max())
        use = next((q for q in (100, 200, 400) if A[q] >= 1), 400)   # < 1 km2 = hillslope, not the stream measured
        i, j = at[use]
        m = f.basins(idxs=np.array([i * n + j])) > 0
        if not (m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any()):
            break
        r *= 1.5                                                   # basin runs off the window
    else:
        raise RuntimeError("basin still reaches the edge of the window")
    g = unary_union([shape(s) for s, v in features.shapes(m.astype("uint8"), mask=m, transform=tf) if v == 1])
    ox, oy = tf * (j + .5, i + .5)
    return dict(geometry=g, area_km2=g.area / 1e6, snap_radius_m=use, snap_m=float(np.hypot(ox - x, oy - y)),
                area_100m=A[100], area_200m=A[200], area_400m=A[400], outlet_z=float(z[i, j]), window_km=2 * r / 1000), (z, tf, up)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/field2026")
    ap.add_argument("--cache", default="data/field2026/glo30")
    ap.add_argument("--tiers", default="/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_field2026/results/qaqc/tiers_preliminary.csv")
    a = ap.parse_args()
    D, cache = Path(a.dir), Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True); (D / "maps_dem").mkdir(exist_ok=True)
    B = gpd.read_file(D / "field_basins.gpkg").to_crs(AEA)
    if "nhm_verdict" not in B:      # keep the fabric-only result: field_basins.py is rerun after this
        B["nhm_verdict"] = B.verdict
        for c in ("local_share", "snap_m", "area_min_km2", "area_max_km2"):
            B["nhm_" + c] = B[c]
    q = pd.read_csv(a.tiers).set_index("folder").q_cms if Path(a.tiers).exists() else pd.Series(dtype=float)
    p = gpd.GeoSeries(gpd.points_from_xy(B.lon, B.lat), crs=4326).to_crs(AEA)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows = []
    for i, r in B.iterrows():
        bad = not (r.nhm_local_share <= .10 and r.nhm_snap_m <= 500)
        val = not bad and r.nhm_area_max_km2 < 800
        if not (bad or val):
            continue
        x, y = p[i].x, p[i].y
        w = 12000.
        if r.geometry is not None and r.nhm_snap_m <= 500:
            b = r.geometry.bounds; w = max(w, x - b[0], b[2] - x, y - b[1], b[3] - y) + 3000
        o, (z, tf, up) = delineate(x, y, w, cache)
        s = []
        if o["area_200m"] > 1.5 * o["area_km2"]:
            s.append(f"bigger stream within 200 m ({o['area_200m']:.0f} km2)")
        if r.nhm_snap_m <= 500 and not .9 * r.nhm_area_min_km2 <= o["area_km2"] <= 1.1 * r.nhm_area_max_km2:
            s.append(f"outside fabric range {r.nhm_area_min_km2:.0f}-{r.nhm_area_max_km2:.0f} km2")
        o["adcp_mm_day"] = float(q.get(r.folder, np.nan)) * 86.4 / o["area_km2"]
        if o["adcp_mm_day"] < .3 or o["adcp_mm_day"] > 80:
            s.append(f"ADCP runoff {o['adcp_mm_day']:.1f} mm/day is implausible")
        rows.append(dict(folder=r.folder, role="validation" if val else "redone", **o, nhm_min=r.nhm_area_min_km2, nhm_max=r.nhm_area_max_km2,
                         status="flag" if s else "ok", warn="; ".join(s)))
        print(f"{r.folder}: {o['area_km2']:.1f} km2 {s or ''}", flush=True)
        fig, ax = plt.subplots(1, 2, figsize=(11, 5.2)); zz = np.where(z == ND, np.nan, z)
        gy, gx = np.gradient(zz, RES); hs = np.clip(.7 + .5 * (gx - gy), 0, 1.2)
        ex = (tf.c, tf.c + z.shape[1] * RES, tf.f - z.shape[0] * RES, tf.f)
        for k, h in enumerate((None, 1200)):
            ax[k].imshow(hs, extent=ex, cmap="gray", vmin=0, vmax=1.2)
            st = np.where(up > (3 if h is None else .5), 1., np.nan); ax[k].imshow(st, extent=ex, cmap="Blues", vmin=0, vmax=1.3, interpolation="nearest")
            gpd.GeoSeries([o["geometry"]]).boundary.plot(ax=ax[k], color="#e07a1f", lw=1.3); ax[k].plot(x, y, "*", color="#d11", ms=13)
            b = o["geometry"].bounds
            if h is None:
                ax[k].set_xlim(min(b[0], x) - 1500, max(b[2], x) + 1500); ax[k].set_ylim(min(b[1], y) - 1500, max(b[3], y) + 1500)
            else:
                ax[k].set_xlim(x - h, x + h); ax[k].set_ylim(y - h, y + h)
            ax[k].set_axis_off(); ax[k].set_title("whole basin" if h is None else "outlet, 2.4 km window (star = ADCP)")
        fig.suptitle(f"{r.folder}: {o['area_km2']:.1f} km² (GLO-30). {'; '.join(s)}", fontsize=10)
        fig.savefig(D / "maps_dem" / f"{r.basin_id}.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    if not rows:
        raise SystemExit("nothing to redo")
    G = gpd.GeoDataFrame(rows, geometry="geometry", crs=AEA)
    (D / "dem_polygons.gpkg").unlink(missing_ok=True); G.to_file(D / "dem_polygons.gpkg", layer="dem")
    T = G.drop(columns="geometry"); T.to_csv(D / "dem_basins.csv", index=False)
    c = ["folder", "area_km2", "nhm_min", "nhm_max", "snap_m", "area_100m", "area_200m", "area_400m", "adcp_mm_day", "status", "warn"]
    with pd.option_context("display.width", 230, "display.max_colwidth", 80):
        V = T[T.role == "validation"].copy()
        V["dem_vs_fabric_pct"] = 100 * (V.area_km2 / V.nhm_max - 1)
        print("\n== VALIDATION: sites the fabric already resolves\n" + V[["folder", "area_km2", "nhm_min", "nhm_max", "dem_vs_fabric_pct", "warn"]].round(1).to_string(index=False))
        print("\n== REDONE\n" + T[T.role == "redone"][c].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
