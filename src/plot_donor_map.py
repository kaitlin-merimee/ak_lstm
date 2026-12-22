#!/usr/bin/env python3
"""
Build the "where does the training data come from" figure:

  Panel A : global map of the Caravan donor basins actually used for training,
            coloured by source sub-dataset, with per-dataset counts.
  Panel B : the Alaska prediction domain + evaluation gauges (+ optional
            i-gauges / ADCP sites).

Design notes
------------
* Nothing is guessed. Every path is an explicit argument and the script
  aborts with a clear message if a file is missing or a column is absent.
* The donor list is the source of truth for *which* basins are plotted, so the
  figure can never disagree with the run config.
* Basemap is optional: cartopy if installed, else a coastline shapefile you
  point at, else a plain graticule. The figure is legible in all three cases.

Example
-------
GROUP=/uufs/chpc.utah.edu/common/home/johnsonrc-group2
python src/plot_donor_map.py \
    --caravan-root $GROUP/CARAVAN/caravan_unified \
    --donor-list   $GROUP/Meyer/ak_lstm/data/basin_lists/donor_strategies/S0_global_all.txt \
    --domain-gpkg  $GROUP/Meyer/ak_lstm/data/core_domain_catchments.gpkg \
    --ak-gauges    $GROUP/Meyer/ak_lstm/configs/basin_lists/maritime_eval_v2.txt \
    --out          $GROUP/Meyer/ak_lstm/figures/donor_map.png

# Panel B also needs gauge coordinates, which the AK attribute dirs lack:
#   --ak-gauge-coords $GROUP/Meyer/ak_lstm/data/<gauge_points>.csv   # gauge_id, lat, lon
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

# --------------------------------------------------------------------------
# Caravan sub-dataset -> display label. Extend if you add regional datasets.
# Keys are matched against the gauge_id prefix (text before the first '_').
# --------------------------------------------------------------------------
DATASET_LABELS = {
    "camels": "CAMELS (US)",
    "camelsaus": "CAMELS-AUS",
    "camelsbr": "CAMELS-BR",
    "camelscl": "CAMELS-CL",
    "camelsgb": "CAMELS-GB",
    "hysets": "HYSETS (N. America)",
    "lamah": "LamaH-CE (Europe)",
    "lamahice": "LamaH-Ice (Iceland)",
    "grdc": "GRDC (global)",
}

DATASET_COLORS = {
    "camels": "#1f77b4",
    "camelsaus": "#ff7f0e",
    "camelsbr": "#2ca02c",
    "camelscl": "#d62728",
    "camelsgb": "#9467bd",
    "hysets": "#8c564b",
    "lamah": "#e377c2",
    "lamahice": "#17becf",
    "grdc": "#bcbd22",
}

FALLBACK_COLOR = "#7f7f7f"


def die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def require(path: Path, what: str) -> Path:
    if not path.exists():
        die(f"{what} not found: {path}")
    return path


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
DEFAULT_EXCLUDE = {
    "alaska",
    "ak_maritime", "akmaritime",
    "ak_interior", "akinterior",
    "ak_igage", "akigage",
    "ak_prediction", "akprediction",
}


def load_caravan_coords(caravan_root: Path, exclude: set[str]) -> pd.DataFrame:
    """Read gauge_id / gauge_lat / gauge_lon from attributes/<ds>/attributes_other_<ds>.csv.

    Verbose by design: prints every directory it considers and the reason for
    every skip, so a silent empty result is impossible.
    """
    attr_dir = require(caravan_root / "attributes", "Caravan attributes directory")

    frames = []
    print(f"  scanning {attr_dir}")
    for sub in sorted(p for p in attr_dir.iterdir() if p.is_dir()):
        ds = sub.name
        if ds.lower() in exclude:
            print(f"    {ds:16s} excluded")
            continue

        csv = sub / f"attributes_other_{ds}.csv"
        if not csv.exists():
            matches = [
                p for p in sub.glob("attributes_other_*.csv")
                if not p.name.endswith(".bak")
            ]
            if not matches:
                print(f"    {ds:16s} no attributes_other_*.csv — skipped")
                continue
            csv = matches[0]

        try:
            df = pd.read_csv(csv)
        except Exception as exc:  # noqa: BLE001
            print(f"    {ds:16s} UNREADABLE ({exc}) — skipped")
            continue

        cols = {c.strip().lower(): c for c in df.columns}
        id_col = cols.get("gauge_id")
        lat_col = cols.get("gauge_lat")
        lon_col = cols.get("gauge_lon")
        if not (id_col and lat_col and lon_col):
            print(f"    {ds:16s} missing gauge_id/lat/lon — has {list(df.columns)[:8]}")
            continue

        sub_df = df[[id_col, lat_col, lon_col]].rename(
            columns={id_col: "gauge_id", lat_col: "lat", lon_col: "lon"}
        )
        sub_df["dataset"] = ds.lower()
        frames.append(sub_df)
        print(f"    {ds:16s} {len(sub_df):>6,} gauges")

    if not frames:
        die(f"no usable attributes_other_*.csv found under {attr_dir}")

    coords = pd.concat(frames, ignore_index=True)
    coords["gauge_id"] = coords["gauge_id"].astype(str).str.strip()
    coords = coords.dropna(subset=["lat", "lon"])
    coords = coords.drop_duplicates(subset="gauge_id")
    print(f"  total: {len(coords):,} gauge coordinates")
    return coords


def load_ak_coords(
    ak_ids: list[str],
    caravan_coords: pd.DataFrame,
    coords_file: Path | None,
    domain_gpkg: Path | None,
) -> pd.DataFrame:
    """Locate the AK evaluation gauges.

    The Alaska attribute directories carry no gauge_lat/gauge_lon, so try, in
    order: (1) the Caravan coords already loaded, (2) an explicit coords file,
    (3) centroids of matching features in the prediction-domain gpkg.
    """
    ak_ids_set = {i.strip() for i in ak_ids}

    hit = caravan_coords[caravan_coords["gauge_id"].isin(ak_ids_set)]
    if len(hit) >= 0.5 * len(ak_ids_set):
        print(f"  AK coords from Caravan attributes: {len(hit)}/{len(ak_ids_set)}")
        return hit.copy()

    if coords_file is not None:
        require(coords_file, "AK gauge coords file")
        if coords_file.suffix.lower() in {".gpkg", ".shp", ".geojson"}:
            import geopandas as gpd

            gdf = gpd.read_file(coords_file)
            if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
                gdf = gdf.to_crs(4326)
            id_col = find_id_column(gdf.columns)
            if id_col is None:
                die(f"{coords_file} has no id-like column; found {list(gdf.columns)}")
            gdf = gdf[match_ids(gdf[id_col], ak_ids_set)]
            if gdf.empty:
                die(f"no ids from the AK list matched column '{id_col}' in {coords_file}")
            pts = gdf.geometry.representative_point()
            out = pd.DataFrame({
                "gauge_id": gdf[id_col].astype(str).values,
                "lat": pts.y.values,
                "lon": pts.x.values,
            })
        else:
            df = pd.read_csv(coords_file)
            cols = {c.strip().lower(): c for c in df.columns}
            id_col = find_id_column(df.columns)
            lat_col = cols.get("gauge_lat") or cols.get("lat") or cols.get("latitude")
            lon_col = cols.get("gauge_lon") or cols.get("lon") or cols.get("longitude")
            if not (id_col and lat_col and lon_col):
                die(f"{coords_file} needs id/lat/lon columns; found {list(df.columns)}")
            df = df[match_ids(df[id_col], ak_ids_set)]
            out = df[[id_col, lat_col, lon_col]].rename(
                columns={id_col: "gauge_id", lat_col: "lat", lon_col: "lon"}
            )
        if out.empty:
            die(f"no AK gauge ids matched {coords_file}")
        print(f"  AK coords from {coords_file.name}: {len(out)}/{len(ak_ids_set)}")
        return out

    if domain_gpkg is not None:
        import geopandas as gpd

        gdf = gpd.read_file(domain_gpkg)
        if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs(4326)
        id_col = find_id_column(gdf.columns)
        if id_col is not None:
            m = gdf[match_ids(gdf[id_col], ak_ids_set)]
            if not m.empty:
                pts = m.geometry.representative_point()
                print(f"  AK coords from domain gpkg centroids: {len(m)}/{len(ak_ids_set)}")
                return pd.DataFrame({
                    "gauge_id": m[id_col].astype(str).values,
                    "lat": pts.y.values,
                    "lon": pts.x.values,
                })

    die(
        "could not locate AK gauge coordinates. The Alaska attribute directories "
        "have no gauge_lat/gauge_lon columns — pass --ak-gauge-coords pointing at "
        "a csv (gauge_id, lat, lon) or a shapefile/gpkg of the gauge points."
    )


def load_basin_list(path: Path, what: str) -> list[str]:
    require(path, what)
    ids = [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if not ids:
        die(f"{what} is empty: {path}")
    print(f"  {what}: {len(ids):,} basins")
    return ids


ID_COLUMN_CANDIDATES = (
    "gauge_id", "gage_id", "site_no", "usgs_site_no", "id", "seg_id",
)


def find_id_column(columns) -> str | None:
    lower = {str(c).strip().lower(): c for c in columns}
    for cand in ID_COLUMN_CANDIDATES:
        if cand in lower:
            return lower[cand]
    return None


def match_ids(series: pd.Series, wanted: set[str]) -> pd.Series:
    """Boolean mask matching `series` against `wanted`, tolerating id prefixes.

    Basin ids look like 'akmaritime_15292000' while spatial layers often store
    the bare USGS site number ('15292000'). Match on the full id first, then on
    the trailing token, then zero-padded to 8 digits.
    """
    s = series.astype(str).str.strip()
    bare = {i.rsplit("_", 1)[-1] for i in wanted}
    padded = {b.zfill(8) for b in bare}
    return (
        s.isin(wanted)
        | s.isin(bare)
        | s.str.zfill(8).isin(padded)
    )


def read_points(path: Path, label: str) -> pd.DataFrame:
    """Read point locations from a csv, shapefile or geopackage -> lat/lon frame."""
    if path.suffix.lower() in {".gpkg", ".shp", ".geojson", ".json"}:
        import geopandas as gpd

        gdf = gpd.read_file(path)
        if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs(4326)
        pts = gdf.geometry.representative_point()
        return pd.DataFrame({"lat": pts.y.values, "lon": pts.x.values})

    df = pd.read_csv(path)
    cols = {c.strip().lower(): c for c in df.columns}
    lat_col = cols.get("lat") or cols.get("latitude") or cols.get("gauge_lat")
    lon_col = cols.get("lon") or cols.get("longitude") or cols.get("gauge_lon")
    if not (lat_col and lon_col):
        die(f"{label} needs lat/lon columns; found {list(df.columns)}")
    return df[[lat_col, lon_col]].rename(columns={lat_col: "lat", lon_col: "lon"})


def dataset_of(gauge_id: str) -> str:
    return gauge_id.split("_", 1)[0].lower()


# --------------------------------------------------------------------------
# Basemap
# --------------------------------------------------------------------------
_LAND_CACHE: dict[str, object] = {}


def draw_basemap(ax, coastline_shp: Path | None = None) -> str:
    """Draw land polygons behind the data. No-op if no shapefile was given."""
    if coastline_shp is None:
        return "none"

    import geopandas as gpd

    key = str(coastline_shp)
    if key not in _LAND_CACHE:
        require(coastline_shp, "coastline shapefile")
        land = gpd.read_file(coastline_shp)
        if land.crs is not None and land.crs.to_epsg() != 4326:
            land = land.to_crs(4326)
        _LAND_CACHE[key] = land
    land = _LAND_CACHE[key]

    land.plot(
        ax=ax, facecolor="#f2f2f0", edgecolor="#c9c9c4",
        linewidth=0.35, zorder=0,
    )
    return "shapefile"


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
def build_figure(
    donor_coords: pd.DataFrame,
    ak_gauges: pd.DataFrame | None,
    domain_gpkg: Path | None,
    igauge_csv: Path | None,
    adcp_csv: Path | None,
    coastline_shp: Path | None,
    out: Path,
    dpi: int,
) -> None:
    fig = plt.figure(figsize=(15, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.05, 1.0], wspace=0.10)
    ax_glob = fig.add_subplot(gs[0, 0])
    ax_ak = fig.add_subplot(gs[0, 1])

    # ---------------- Panel A: global donors ----------------
    draw_basemap(ax_glob, coastline_shp=coastline_shp)

    counts = donor_coords["dataset"].value_counts()
    handles = []
    for ds, n in counts.items():
        sub = donor_coords[donor_coords["dataset"] == ds]
        color = DATASET_COLORS.get(ds, FALLBACK_COLOR)
        ax_glob.scatter(
            sub["lon"],
            sub["lat"],
            s=1.6,
            c=color,
            alpha=0.55,
            linewidths=0,
            zorder=2,
        )
        label = DATASET_LABELS.get(ds, ds)
        handles.append(
            Line2D(
                [], [], marker="o", linestyle="none", markersize=5,
                markerfacecolor=color, markeredgecolor="none",
                label=f"{label}  (n={n:,})",
            )
        )

    ax_glob.set_xlim(-180, 180)
    ax_glob.set_ylim(-60, 84)
    ax_glob.set_aspect("equal")
    ax_glob.set_xticks(range(-180, 181, 60))
    ax_glob.set_yticks(range(-60, 91, 30))
    ax_glob.tick_params(labelsize=8, colors="#666666")
    ax_glob.grid(True, linewidth=0.3, color="#dddddd", zorder=1)
    for spine in ax_glob.spines.values():
        spine.set_color("#cccccc")

    ax_glob.set_title(
        f"Caravan donor basins used for pre-training  (n={len(donor_coords):,})",
        fontsize=11, fontweight="bold", pad=8,
    )
    ax_glob.legend(
        handles=handles, loc="lower left", fontsize=7.5, frameon=True,
        framealpha=0.9, borderpad=0.6, labelspacing=0.35,
    )

    # ---------------- Panel B: Alaska ----------------
    draw_basemap(ax_ak, coastline_shp=coastline_shp)

    if domain_gpkg is not None:
        import geopandas as gpd

        require(domain_gpkg, "prediction-domain gpkg")
        dom = gpd.read_file(domain_gpkg)
        if dom.crs is not None and dom.crs.to_epsg() != 4326:
            dom = dom.to_crs(4326)
        dom.plot(
            ax=ax_ak, facecolor="#e8eef4", edgecolor="#b7c4d1",
            linewidth=0.15, zorder=1,
        )
        n_seg = len(dom)
    else:
        n_seg = None

    ak_handles = []
    if n_seg is not None:
        ak_handles.append(
            Line2D([], [], marker="s", linestyle="none", markersize=7,
                   markerfacecolor="#e8eef4", markeredgecolor="#b7c4d1",
                   label=f"Prediction domain (n={n_seg:,} segments)")
        )

    if ak_gauges is not None and len(ak_gauges):
        ax_ak.scatter(
            ak_gauges["lon"], ak_gauges["lat"], s=26, c="#d62728",
            edgecolors="white", linewidths=0.6, zorder=4,
        )
        ak_handles.append(
            Line2D([], [], marker="o", linestyle="none", markersize=6,
                   markerfacecolor="#d62728", markeredgecolor="white",
                   label=f"Evaluation gauges (n={len(ak_gauges)})")
        )

    for csv, color, marker, label in (
        (igauge_csv, "#2ca02c", "^", "APRFC i-gauges"),
        (adcp_csv, "#111111", "*", "ADCP survey sites"),
    ):
        if csv is None:
            continue
        require(csv, f"{label} file")
        df = read_points(csv, label)
        size = 90 if marker == "*" else 34
        ax_ak.scatter(
            df["lon"], df["lat"], s=size, c=color, marker=marker,
            edgecolors="white", linewidths=0.6, zorder=5,
        )
        ak_handles.append(
            Line2D([], [], marker=marker, linestyle="none", markersize=8,
                   markerfacecolor=color, markeredgecolor="white",
                   label=f"{label} (n={len(df)})")
        )

    if ak_gauges is not None and len(ak_gauges):
        pad_x, pad_y = 3.0, 1.5
        ax_ak.set_xlim(ak_gauges["lon"].min() - pad_x, ak_gauges["lon"].max() + pad_x)
        ax_ak.set_ylim(ak_gauges["lat"].min() - pad_y, ak_gauges["lat"].max() + pad_y)
    ax_ak.set_aspect("equal", adjustable="box")
    ax_ak.tick_params(labelsize=8, colors="#666666")
    ax_ak.grid(True, linewidth=0.3, color="#dddddd", zorder=0)
    for spine in ax_ak.spines.values():
        spine.set_color("#cccccc")
    ax_ak.set_title(
        "Alaska target domain", fontsize=11, fontweight="bold", pad=8
    )
    if ak_handles:
        ax_ak.legend(
            handles=ak_handles, loc="lower left", fontsize=7.5,
            frameon=True, framealpha=0.9, borderpad=0.6, labelspacing=0.35,
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {out}")


# --------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--caravan-root", type=Path, required=True,
                   help="Caravan root (must contain attributes/)")
    p.add_argument("--donor-list", type=Path, required=True,
                   help="text file, one gauge_id per line — the training basins")
    p.add_argument("--ak-gauges", type=Path, default=None,
                   help="text file of AK evaluation gauge_ids (Caravan-style ids)")
    p.add_argument("--ak-gauge-coords", type=Path, default=None,
                   help="csv (gauge_id, lat, lon) or point shp/gpkg for AK gauges; "
                        "needed because AK attribute dirs carry no coordinates")
    p.add_argument("--exclude-datasets", nargs="*", default=sorted(DEFAULT_EXCLUDE),
                   help="attribute subdirectories to leave out of the donor panel")
    p.add_argument("--domain-gpkg", type=Path, default=None,
                   help="prediction-domain catchments, e.g. core_domain_catchments.gpkg")
    p.add_argument("--igauge-csv", type=Path, default=None,
                   help="csv/shp/gpkg of APRFC i-gauge locations")
    p.add_argument("--adcp-csv", type=Path, default=None,
                   help="csv/shp/gpkg of ADCP survey sites")
    p.add_argument("--coastline-shp", type=Path, default=None,
                   help="optional coastline/land shapefile for the basemap")
    p.add_argument("--out", type=Path, default=Path("figures/donor_map.png"))
    p.add_argument("--dpi", type=int, default=300)
    args = p.parse_args()

    print("Loading Caravan coordinates ...")
    coords = load_caravan_coords(args.caravan_root,
                                 {d.lower() for d in args.exclude_datasets})

    print("Loading donor list ...")
    donors = load_basin_list(args.donor_list, "donor list")

    donor_coords = coords[coords["gauge_id"].isin(donors)].copy()
    missing = len(donors) - len(donor_coords)
    if missing:
        print(f"  ! {missing:,} donor ids had no coordinates in Caravan attributes")
        if missing > 0.05 * len(donors):
            die("more than 5% of donors are missing coordinates — check id formatting "
                "(Caravan ids look like 'camels_01013500'; AK aliases are underscore-free)")
    print(f"  plotting {len(donor_coords):,} donors across "
          f"{donor_coords['dataset'].nunique()} sub-datasets")

    ak_coords = None
    if args.ak_gauges is not None:
        ak_ids = load_basin_list(args.ak_gauges, "AK gauge list")
        ak_coords = load_ak_coords(
            ak_ids, coords, args.ak_gauge_coords, args.domain_gpkg
        )

    build_figure(
        donor_coords=donor_coords,
        ak_gauges=ak_coords,
        domain_gpkg=args.domain_gpkg,
        igauge_csv=args.igauge_csv,
        adcp_csv=args.adcp_csv,
        coastline_shp=args.coastline_shp,
        out=args.out,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
