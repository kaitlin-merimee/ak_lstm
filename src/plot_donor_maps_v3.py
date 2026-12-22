#!/usr/bin/env python
"""
plot_donor_maps_v3.py -- two separate manuscript figures for the c3 donor pool.

  fig 1  global donor basins, coloured by Caravan sub-dataset, Robinson projection
  fig 2  Alaska maritime prediction domain + evaluation gauges, Alaska Albers
         (EPSG:3338), with a scale bar and north arrow

Basemap comes from a local Natural Earth shapefile, so nothing is downloaded --
cartopy's own feature download is blocked on CHPC.

The Alaska figure is projected (Albers) so distances are true and a scale bar is
meaningful. The global figure carries no scale bar: on any world projection the
scale varies with latitude, so a single bar would be wrong almost everywhere.

Example
-------
GROUP=/uufs/chpc.utah.edu/common/home/johnsonrc-group2
R=$GROUP/Meyer/ak_lstm
python src/plot_donor_maps_v3.py \
    --caravan-root $GROUP/CARAVAN/caravan_unified \
    --donor-list   $R/data/basin_lists/v3/donors_train_v3.txt \
    --ak-gauges    $R/data/basin_lists/v3/maritime_eval_v3.txt \
    --ak-gauge-coords $R/data/spatial/gauge_inventory_combined.gpkg \
    --domain-gpkg  $R/data/spatial/core_domain_catchments.gpkg \
    --land-shp     $R/data/spatial/naturalearth/ne_110m_land.shp \
    --outdir       $R/figures/c3
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import cartopy.crs as ccrs
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cartopy.feature import ShapelyFeature
from matplotlib.lines import Line2D

DATASET_LABELS = {
    "camels": "CAMELS (US)", "camelsaus": "CAMELS-AUS", "camelsbr": "CAMELS-BR",
    "camelscl": "CAMELS-CL", "camelsgb": "CAMELS-GB", "hysets": "HYSETS (N. America)",
    "lamah": "LamaH-CE (Europe)", "lamahice": "LamaH-Ice (Iceland)",
    "grdc": "GRDC (global)", "akinterior": "Interior Alaska",
}
DATASET_COLORS = {
    "camels": "#1f77b4", "camelsaus": "#ff7f0e", "camelsbr": "#2ca02c",
    "camelscl": "#d62728", "camelsgb": "#9467bd", "hysets": "#8c564b",
    "lamah": "#e377c2", "lamahice": "#17becf", "grdc": "#bcbd22",
    "akinterior": "#000000",
}
LAND_FACE = "#f4f2ee"
LAND_EDGE = "#c8c4bd"
OCEAN = "#ffffff"


def die(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def read_list(p):
    return [l.strip() for l in Path(p).read_text().splitlines()
            if l.strip() and not l.startswith("#")]


def load_caravan_coords(root: Path):
    """gauge_id / lat / lon from every attributes_other_*.csv under attributes/."""
    attr = root / "attributes"
    frames = []
    for sub in sorted(p for p in attr.iterdir() if p.is_dir()):
        g = glob.glob(str(sub / "attributes_other_*.csv"))
        g = [x for x in g if not x.endswith(".bak")]
        if not g:
            continue
        df = pd.read_csv(g[0])
        cols = {c.strip().lower(): c for c in df.columns}
        i, la, lo = cols.get("gauge_id"), cols.get("gauge_lat"), cols.get("gauge_lon")
        if not (i and la and lo):
            continue
        d = df[[i, la, lo]].rename(columns={i: "gauge_id", la: "lat", lo: "lon"})
        frames.append(d)
    if not frames:
        die(f"no usable attributes_other_*.csv under {attr}")
    C = pd.concat(frames, ignore_index=True)
    C["gauge_id"] = C["gauge_id"].astype(str).str.strip()
    return C.dropna(subset=["lat", "lon"]).drop_duplicates("gauge_id")


def land_feature(shp: Path, crs=ccrs.PlateCarree()):
    land = gpd.read_file(shp)
    if land.crs is not None and land.crs.to_epsg() != 4326:
        land = land.to_crs(4326)
    return ShapelyFeature(land.geometry.values, crs,
                          facecolor=LAND_FACE, edgecolor=LAND_EDGE, linewidth=0.4)


# ------------------------------------------------------------------ figure 1
def fig_global(donors: pd.DataFrame, land_shp: Path, out: Path, dpi: int):
    proj = ccrs.Robinson()
    fig = plt.figure(figsize=(13, 6.6))
    ax = fig.add_subplot(1, 1, 1, projection=proj)
    ax.set_global()
    ax.set_facecolor(OCEAN)
    ax.add_feature(land_feature(land_shp), zorder=0)
    gl = ax.gridlines(draw_labels=False, linewidth=0.3, color="#dddddd", zorder=1)
    gl.xlocator = matplotlib.ticker.FixedLocator(range(-180, 181, 60))
    gl.ylocator = matplotlib.ticker.FixedLocator(range(-60, 91, 30))

    handles = []
    for ds, n in donors["dataset"].value_counts().items():
        s = donors[donors["dataset"] == ds]
        c = DATASET_COLORS.get(ds, "#7f7f7f")
        ax.scatter(s["lon"], s["lat"], s=2.0, c=c, alpha=0.6, linewidths=0,
                   transform=ccrs.PlateCarree(), zorder=3)
        handles.append(Line2D([], [], marker="o", linestyle="none", markersize=5,
                              markerfacecolor=c, markeredgecolor="none",
                              label=f"{DATASET_LABELS.get(ds, ds)}  (n={n:,})"))

    ax.set_title(f"Caravan donor basins used for pre-training  (n={len(donors):,})",
                 fontsize=12, fontweight="bold", pad=10)
    ax.legend(handles=handles, loc="lower left", fontsize=8, frameon=True,
              framealpha=0.92, borderpad=0.6, labelspacing=0.35)
    ax.spines["geo"].set_edgecolor("#bbbbbb")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
    print("wrote", out)
    plt.close(fig)


# ------------------------------------------------------------------ figure 2
def add_scalebar(ax, length_km, location=(0.08, 0.06), lw=3.2, fontsize=9):
    """Horizontal scale bar in projected metres. ax must be a projected axes."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    L = length_km * 1000.0
    xs = x0 + (x1 - x0) * location[0]
    ys = y0 + (y1 - y0) * location[1]
    ax.plot([xs, xs + L], [ys, ys], color="black", lw=lw,
            solid_capstyle="butt", zorder=10)
    ax.plot([xs, xs], [ys - (y1 - y0) * 0.008, ys + (y1 - y0) * 0.008],
            color="black", lw=1.2, zorder=10)
    ax.plot([xs + L, xs + L], [ys - (y1 - y0) * 0.008, ys + (y1 - y0) * 0.008],
            color="black", lw=1.2, zorder=10)
    ax.text(xs + L / 2, ys + (y1 - y0) * 0.018, f"{length_km:g} km",
            ha="center", va="bottom", fontsize=fontsize, zorder=10)


def add_north_arrow(ax, location=(0.94, 0.88), size=0.055, fontsize=11):
    """North arrow. In Albers, grid north is close enough to true north here."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x = x0 + (x1 - x0) * location[0]
    y = y0 + (y1 - y0) * location[1]
    dy = (y1 - y0) * size
    ax.annotate("", xy=(x, y + dy), xytext=(x, y),
                arrowprops=dict(facecolor="black", edgecolor="black",
                                width=2.0, headwidth=9, headlength=9),
                zorder=10)
    ax.text(x, y + dy * 1.12, "N", ha="center", va="bottom",
            fontsize=fontsize, fontweight="bold", zorder=10)


def fig_alaska(domain_gpkg: Path, ak_pts: pd.DataFrame, land_shp: Path,
               igauge: Path | None, adcp: Path | None,
               scalebar_km: float, out: Path, dpi: int):
    proj = ccrs.AlbersEqualArea(central_longitude=-154, central_latitude=50,
                                standard_parallels=(55, 65))
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(1, 1, 1, projection=proj)
    ax.set_facecolor(OCEAN)
    ax.add_feature(land_feature(land_shp), zorder=0)

    dom = gpd.read_file(domain_gpkg)
    if dom.crs is None:
        die("domain gpkg has no CRS")
    dom = dom.to_crs(4326)
    ax.add_geometries(dom.geometry.values, crs=ccrs.PlateCarree(),
                      facecolor="#cfdcea", edgecolor="#9fb4c9",
                      linewidth=0.12, zorder=2)

    ax.scatter(ak_pts["lon"], ak_pts["lat"], s=34, c="#d62728",
               edgecolors="white", linewidths=0.7,
               transform=ccrs.PlateCarree(), zorder=5)

    handles = [
        Line2D([], [], marker="s", linestyle="none", markersize=8,
               markerfacecolor="#cfdcea", markeredgecolor="#9fb4c9",
               label=f"Maritime prediction domain (n={len(dom):,} segments)"),
        Line2D([], [], marker="o", linestyle="none", markersize=7,
               markerfacecolor="#d62728", markeredgecolor="white",
               label=f"Evaluation gauges (n={len(ak_pts)})"),
    ]

    for path, color, marker, label, size in (
        (igauge, "#2ca02c", "^", "APRFC i-gauges", 34),
        (adcp, "#111111", "*", "ADCP survey sites", 95),
    ):
        if path is None:
            continue
        g = gpd.read_file(path) if path.suffix.lower() in {".gpkg", ".shp", ".geojson"} \
            else None
        if g is not None:
            g = g.to_crs(4326)
            pt = g.geometry.representative_point()
            xs, ys = pt.x.values, pt.y.values
        else:
            d = pd.read_csv(path)
            cols = {c.strip().lower(): c for c in d.columns}
            xs = d[cols.get("lon") or cols.get("longitude")].values
            ys = d[cols.get("lat") or cols.get("latitude")].values
        ax.scatter(xs, ys, s=size, c=color, marker=marker, edgecolors="white",
                   linewidths=0.6, transform=ccrs.PlateCarree(), zorder=6)
        handles.append(Line2D([], [], marker=marker, linestyle="none", markersize=9,
                              markerfacecolor=color, markeredgecolor="white",
                              label=f"{label} (n={len(xs)})"))

    # extent from the domain, with a margin
    minx, miny, maxx, maxy = dom.total_bounds
    ax.set_extent([minx - 2.5, maxx + 2.0, miny - 1.2, maxy + 1.2],
                  crs=ccrs.PlateCarree())

    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#dddddd", zorder=1)
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"size": 8, "color": "#666666"}

    add_scalebar(ax, scalebar_km)
    add_north_arrow(ax)

    ax.set_title("Alaska maritime prediction domain and evaluation gauges",
                 fontsize=12, fontweight="bold", pad=10)
    ax.legend(handles=handles, loc="lower right", fontsize=8.5, frameon=True,
              framealpha=0.92, borderpad=0.6, labelspacing=0.35)
    ax.spines["geo"].set_edgecolor("#bbbbbb")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
    print("wrote", out)
    plt.close(fig)


# ---------------------------------------------------------------------- main
def resolve_ak_points(ak_ids, coords_path: Path):
    """Match the eval list against a gauge point layer, exactly, without padding.

    gauge_inventory_combined.gpkg has duplicate rows per site (usgs_discharge and
    linked_usgs_igage), so de-duplicate on the bare site id or the plotted count
    overshoots the list.
    """
    bare = {i.rsplit("_", 1)[-1] for i in ak_ids}
    g = gpd.read_file(coords_path)
    if g.crs is not None and g.crs.to_epsg() != 4326:
        g = g.to_crs(4326)
    idcol = next((c for c in ("usgs_site_no", "gauge_id", "site_no", "id")
                  if c in g.columns), None)
    if idcol is None:
        die(f"{coords_path} has no id column; found {list(g.columns)}")
    g["_id"] = g[idcol].astype(str).str.strip()
    m = g[g["_id"].isin(bare)].drop_duplicates("_id")
    missing = bare - set(m["_id"])
    print(f"  AK gauges matched: {len(m)}/{len(bare)}"
          + (f"  MISSING: {sorted(missing)}" if missing else ""))
    pt = m.geometry.representative_point()
    return pd.DataFrame({"gauge_id": m["_id"].values,
                         "lat": pt.y.values, "lon": pt.x.values})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--caravan-root", type=Path, required=True)
    p.add_argument("--donor-list", type=Path, required=True)
    p.add_argument("--ak-gauges", type=Path, required=True)
    p.add_argument("--ak-gauge-coords", type=Path, required=True)
    p.add_argument("--domain-gpkg", type=Path, required=True)
    p.add_argument("--land-shp", type=Path, required=True)
    p.add_argument("--igauge", type=Path, default=None)
    p.add_argument("--adcp", type=Path, default=None)
    p.add_argument("--scalebar-km", type=float, default=500)
    p.add_argument("--outdir", type=Path, default=Path("figures/c3"))
    p.add_argument("--dpi", type=int, default=300)
    a = p.parse_args()

    print("loading donor coordinates ...")
    C = load_caravan_coords(a.caravan_root)
    donors = read_list(a.donor_list)
    D = C[C["gauge_id"].isin(donors)].copy()
    D["dataset"] = D["gauge_id"].str.split("_").str[0].str.lower()
    missing = len(donors) - len(D)
    print(f"  {len(D):,} of {len(donors):,} donors have coordinates"
          + (f"  ({missing} without -- these are not plotted)" if missing else ""))

    fig_global(D, a.land_shp, a.outdir / "donor_pool_global_v3.png", a.dpi)

    print("locating AK evaluation gauges ...")
    ak_ids = read_list(a.ak_gauges)
    ak_pts = resolve_ak_points(ak_ids, a.ak_gauge_coords)

    fig_alaska(a.domain_gpkg, ak_pts, a.land_shp, a.igauge, a.adcp,
               a.scalebar_km, a.outdir / "ak_domain_v3.png", a.dpi)


if __name__ == "__main__":
    main()
