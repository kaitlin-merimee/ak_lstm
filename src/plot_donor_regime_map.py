#!/usr/bin/env python
"""
plot_donor_regime_map.py -- global donor map coloured by hydrologic regime.

Regime membership comes from the R_rain / R_snow / R_melt donor-strategy lists,
intersected with the v3 donor pool. Donors in none of the three are drawn grey
as "unlabelled" and counted, because a large unlabelled fraction means the
regime classifier never covered part of the pool.

NOTE for the caption: these regime labels are derived from observed hydrographs,
so they are available for donors but not for an ungauged target.

Example
-------
GROUP=/uufs/chpc.utah.edu/common/home/johnsonrc-group2
R=$GROUP/Meyer/ak_lstm
python src/plot_donor_regime_map.py \
    --caravan-root $GROUP/CARAVAN/caravan_unified \
    --donor-list   $R/data/basin_lists/v3/donors_train_v3.txt \
    --regime-dir   $R/data/basin_lists/donor_strategies \
    --land-shp     $R/data/spatial/naturalearth/ne_110m_land.shp \
    --out          $R/figures/c3/donor_pool_regime_v3.png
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
import pandas as pd
from cartopy.feature import ShapelyFeature
from matplotlib.lines import Line2D

# regime file stem -> (legend label, colour).  Colour-blind-safe set.
REGIMES = {
    "R_rain": ("Rain-dominated", "#4477aa"),
    "R_snow": ("Snow-dominated", "#66ccee"),
    "R_melt": ("Melt / glacier-influenced", "#ee6677"),
}
UNLABELLED = ("Unlabelled", "#cccccc")

LAND_FACE = "#f4f2ee"
LAND_EDGE = "#c8c4bd"


def die(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def read_list(p: Path):
    return [l.strip() for l in Path(p).read_text().splitlines()
            if l.strip() and not l.startswith("#")]


def load_caravan_coords(root: Path) -> pd.DataFrame:
    attr = root / "attributes"
    if not attr.exists():
        die(f"no attributes dir under {root}")
    frames = []
    for sub in sorted(p for p in attr.iterdir() if p.is_dir()):
        g = [x for x in glob.glob(str(sub / "attributes_other_*.csv"))
             if not x.endswith(".bak")]
        if not g:
            continue
        df = pd.read_csv(g[0])
        cols = {c.strip().lower(): c for c in df.columns}
        i, la, lo = cols.get("gauge_id"), cols.get("gauge_lat"), cols.get("gauge_lon")
        if not (i and la and lo):
            continue
        frames.append(df[[i, la, lo]].rename(
            columns={i: "gauge_id", la: "lat", lo: "lon"}))
    if not frames:
        die(f"no usable attributes_other_*.csv under {attr}")
    C = pd.concat(frames, ignore_index=True)
    C["gauge_id"] = C["gauge_id"].astype(str).str.strip()
    return C.dropna(subset=["lat", "lon"]).drop_duplicates("gauge_id")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--caravan-root", type=Path, required=True)
    p.add_argument("--donor-list", type=Path, required=True)
    p.add_argument("--regime-dir", type=Path, required=True)
    p.add_argument("--land-shp", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("figures/c3/donor_pool_regime_v3.png"))
    p.add_argument("--dpi", type=int, default=300)
    a = p.parse_args()

    donors = read_list(a.donor_list)
    print(f"donor pool: {len(donors):,}")

    C = load_caravan_coords(a.caravan_root)
    D = C[C["gauge_id"].isin(donors)].copy()
    print(f"with coordinates: {len(D):,}"
          + (f"  ({len(donors) - len(D)} without -- not plotted)"
             if len(D) != len(donors) else ""))

    # --- regime labels, with an overlap check -------------------------------
    D["regime"] = "Unlabelled"
    seen = {}
    for stem, (label, _) in REGIMES.items():
        f = a.regime_dir / f"{stem}.txt"
        if not f.exists():
            print(f"  ! missing {f.name} -- that regime will not appear")
            continue
        members = set(read_list(f))
        overlap = [g for g in members if g in seen]
        if overlap:
            print(f"  ! {len(overlap)} basins in both {seen[overlap[0]]} and {stem} "
                  f"(later label wins)")
        for g in members:
            seen[g] = stem
        D.loc[D["gauge_id"].isin(members), "regime"] = label
        print(f"  {stem:<8} list={len(members):>6,}  in v3 pool="
              f"{int(D['regime'].eq(label).sum()):>6,}")

    n_un = int(D["regime"].eq("Unlabelled").sum())
    print(f"  unlabelled: {n_un:,} ({100 * n_un / len(D):.1f}% of plotted donors)")
    if n_un > 0.25 * len(D):
        print("  WARNING: over a quarter of the pool has no regime label -- the "
              "regime classifier does not cover the v3 pool")

    # --- figure --------------------------------------------------------------
    land = gpd.read_file(a.land_shp)
    if land.crs is not None and land.crs.to_epsg() != 4326:
        land = land.to_crs(4326)

    fig = plt.figure(figsize=(13, 6.6))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
    ax.set_global()
    ax.add_feature(ShapelyFeature(land.geometry.values, ccrs.PlateCarree(),
                                  facecolor=LAND_FACE, edgecolor=LAND_EDGE,
                                  linewidth=0.4), zorder=0)
    gl = ax.gridlines(draw_labels=False, linewidth=0.3, color="#dddddd", zorder=1)
    gl.xlocator = matplotlib.ticker.FixedLocator(range(-180, 181, 60))
    gl.ylocator = matplotlib.ticker.FixedLocator(range(-60, 91, 30))

    # unlabelled first so the regimes draw on top
    order = [UNLABELLED] + [v for v in REGIMES.values()]
    handles = []
    for label, colour in order:
        s = D[D["regime"] == label]
        if s.empty:
            continue
        ax.scatter(s["lon"], s["lat"], s=2.0, c=colour, alpha=0.65, linewidths=0,
                   transform=ccrs.PlateCarree(),
                   zorder=2 if label == UNLABELLED[0] else 3)
        handles.append(Line2D([], [], marker="o", linestyle="none", markersize=5,
                              markerfacecolor=colour, markeredgecolor="none",
                              label=f"{label}  (n={len(s):,})"))

    ax.set_title(f"Donor basins by hydrologic regime  (n={len(D):,})",
                 fontsize=12, fontweight="bold", pad=10)
    ax.legend(handles=handles, loc="lower left", fontsize=8, frameon=True,
              framealpha=0.92, borderpad=0.6, labelspacing=0.35)
    ax.spines["geo"].set_edgecolor("#bbbbbb")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight", facecolor="white")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
