#!/usr/bin/env python
"""rebuild_polygon_forcing.py -- ERA5-Land forcing for the basin polygon rule v1.

The gauges whose basin polygon changed (data/protocol/basin_polygon_rule_v1.csv,
inputs_rebuild = True; polygons in data/spatial/usgs_ref_polygons_v1.gpkg) get
new basin-mean forcing, computed exactly the way extend_era5.py --stage catch
computes catchment forcing:

  * same yearly .nc files (main grid + east strip, joined the same way)
  * exactextract cell coverage of each polygon on the same 0.1 deg raster
  * per-variable mask = cells finite at the first time step, mean = coverage-
    weighted over masked cells
  * PET sign flipped (FLIP_PET), as stage_assemble does

Only the rows/cols the polygons touch are loaded, so this is fast.

Three modes (run in this order):

  compute   python src/rebuild_polygon_forcing.py compute
            -> data/forcing_polygon_v1/polygon_forcing_v1.npz   (raw units)
            Also runs the CHECK: recomputes --check-n fabric catchments from
            core_domain_catchments.gpkg with this code and compares them with
            alaska_forcing/catchment_forcing/*.npy. They must agree to ~1e-5;
            if they don't, this code is not the pipeline's method -- stop.

  preview   python src/rebuild_polygon_forcing.py preview
            Compares new vs current CSV forcing per gauge (mean ratio, corr).
            Read-only.

  apply     python src/rebuild_polygon_forcing.py apply
            Backs up each CSV to timeseries/csv/_backup_polygon_rule_v1/akmaritime/
            then replaces the forcing columns (nb06 unit conversions), leaving
            streamflow and every other column untouched. Refuses a gauge whose
            backup already exists (already applied).

Submit compute as a batch job (slurm/rebuild_polygon_forcing.slurm).
"""
import argparse
import gc
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---- constants copied from src/extend_era5.py (keep in sync) ----------------
AF = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/alaska_forcing")
FORC = AF / "era5_daily_gee"
OUT_E = AF / "era5_daily_gee_east"
CATF = AF / "catchment_forcing"
SPATIAL = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm/data/spatial")
RES = 0.1
VARS = ["total_precipitation_sum", "temperature_2m", "temperature_2m_min",
        "temperature_2m_max", "potential_evaporation_sum",
        "snow_depth_water_equivalent", "dewpoint_temperature_2m",
        "surface_net_solar_radiation_sum", "surface_net_thermal_radiation_sum",
        "surface_pressure", "u_component_of_wind_10m", "v_component_of_wind_10m",
        "volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2",
        "volumetric_soil_water_layer_3", "volumetric_soil_water_layer_4"]
FLIP_PET = True
YEARS = range(1980, 2027)

TS = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN/caravan_unified/timeseries/csv")
SUB = "akmaritime"
BACKUP = TS / "_backup_polygon_rule_v1" / SUB

# ---- nb06 cell 17 conversions: CSV column <- (raw var, function) ------------
CONV = {
    "total_precipitation_sum": ("total_precipitation_sum", lambda x: x * 1000),
    "temperature_2m_mean": ("temperature_2m", lambda x: x - 273.15),
    "temperature_2m_min": ("temperature_2m_min", lambda x: x - 273.15),
    "temperature_2m_max": ("temperature_2m_max", lambda x: x - 273.15),
    "potential_evaporation_sum_ERA5_LAND": ("potential_evaporation_sum", lambda x: x * 1000),
    "dewpoint_temperature_2m_mean": ("dewpoint_temperature_2m", lambda x: x - 273.15),
    "snow_depth_water_equivalent_mean": ("snow_depth_water_equivalent", lambda x: x * 1000),
    "surface_pressure_mean": ("surface_pressure", lambda x: x / 1000),
    "surface_net_solar_radiation_mean": ("surface_net_solar_radiation_sum", lambda x: x / 86400),
    "surface_net_thermal_radiation_mean": ("surface_net_thermal_radiation_sum", lambda x: x / 86400),
    "u_component_of_wind_10m_mean": ("u_component_of_wind_10m", lambda x: x),
    "v_component_of_wind_10m_mean": ("v_component_of_wind_10m", lambda x: x),
    **{f"volumetric_soil_water_layer_{L}_mean": (f"volumetric_soil_water_layer_{L}", lambda x: x)
       for L in (1, 2, 3, 4)},
}


# ---------------------------------------------------------------- grid
def open_grid():
    """Main + east strip joined exactly as stage_catch does."""
    import xarray as xr
    main = xr.open_mfdataset(sorted(Path(FORC).glob("*.nc")), combine="by_coords")
    eas = xr.open_mfdataset(sorted(Path(OUT_E).glob("*.nc")), combine="by_coords")
    if main.sizes["time"] != eas.sizes["time"]:
        sys.exit("main and east cover different periods")
    eas2 = eas.sel(lon=eas.lon > main.lon.max())
    eas2 = eas2.reindex(lat=main.lat, method="nearest", tolerance=1e-6)
    return xr.concat([main, eas2], dim="lon").sortby("lon")


def weights(full, gdf, id_col, allow_empty=False):
    """Coverage matrix W (n_poly x n_cells), same call as stage_catch."""
    import scipy.sparse as sp
    from exactextract import exact_extract
    from exactextract.raster import NumPyRasterSource

    lat, lon = full.lat.values, full.lon.values
    arr = full["temperature_2m"].isel(time=0).values
    nlat, nlon = arr.shape
    rast = NumPyRasterSource(arr,
                             xmin=lon.min() - RES / 2, xmax=lon.max() + RES / 2,
                             ymin=lat.min() - RES / 2, ymax=lat.max() + RES / 2,
                             srs_wkt="EPSG:4326")
    cov = exact_extract(rast, gdf.to_crs(4326), ["cell_id", "coverage"],
                        include_cols=[id_col], output="pandas")
    if cov.cell_id.apply(lambda v: np.ndim(v) > 0).any():
        cov = pd.concat([pd.DataFrame({id_col: r[id_col], "cell_id": np.asarray(r.cell_id),
                                       "coverage": np.asarray(r.coverage)})
                         for _, r in cov.iterrows()], ignore_index=True)
    cov = cov[cov.coverage > 0]
    ids = gdf[id_col].tolist()
    idx = {c: i for i, c in enumerate(ids)}
    W = sp.csr_matrix((cov.coverage.to_numpy(),
                       (cov[id_col].map(idx).to_numpy(), cov.cell_id.astype(int).to_numpy())),
                      shape=(len(ids), nlat * nlon))
    empty = [ids[i] for i in np.where(np.asarray(W.sum(1)).ravel() == 0)[0]]
    if empty and not allow_empty:
        sys.exit(f"polygons with no grid coverage: {empty}")
    if allow_empty:
        return W, nlat, nlon, empty
    return W, nlat, nlon


def basin_means(full, W, nlat, nlon, years=None):
    """Coverage-weighted means for every variable, loading only the touched window."""
    import scipy.sparse as sp
    cells = np.unique(W.indices)
    rows, cols = cells // nlon, cells % nlon
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    sub = full.isel(lat=slice(r0, r1), lon=slice(c0, c1))
    nl, nc = r1 - r0, c1 - c0
    # remap W columns from full-grid ids to window ids
    coo = W.tocoo()
    rr, cc = coo.col // nlon - r0, coo.col % nlon - c0
    Ws = sp.csr_matrix((coo.data, (coo.row, rr * nc + cc)), shape=(W.shape[0], nl * nc))

    s0 = sub.isel(time=0).load()
    masks, norms = {}, {}
    for v in VARS:
        m = np.isfinite(s0[v].values).ravel().astype(float)
        n = np.asarray(Ws.multiply(m).sum(1)).ravel()
        n[n == 0] = np.nan
        masks[v], norms[v] = m, n

    out = {v: [] for v in VARS}
    dates = []
    for yr in (YEARS if years is None else years):
        ds = sub.sel(time=slice(f"{yr}-01-01", f"{yr}-12-31")).load()
        T = ds.sizes["time"]
        if T == 0:
            print(f"  {yr}: no data, stopping")
            break
        dates.append(ds.time.values.astype("datetime64[D]"))
        for v in VARS:
            data = np.nan_to_num(ds[v].values.reshape(T, -1), nan=0.0)
            out[v].append(((Ws.multiply(masks[v]) @ data.T) / norms[v][:, None]).astype(np.float32))
        ds.close()
        print(f"  {yr}: {T} days", flush=True)
        gc.collect()
    if not dates:
        sys.exit("no data loaded")
    res = {v: np.concatenate(out[v], axis=1) for v in VARS}
    if FLIP_PET:
        res["potential_evaporation_sum"] = -res["potential_evaporation_sum"]
    return res, np.concatenate(dates)


# ---------------------------------------------------------------- modes
def do_compute(a):
    import geopandas as gpd
    rule = pd.read_csv(a.rule, dtype={"site_no": str})
    want = rule.loc[rule.inputs_rebuild.astype(str).str.lower() == "true", "site_no"].tolist()
    poly = gpd.read_file(a.polygons)
    poly["site_no"] = poly.site_no.astype(str)
    if sorted(poly.site_no) != sorted(want):
        sys.exit(f"polygon file and rule table disagree: "
                 f"only in polygons {sorted(set(poly.site_no) - set(want))}, "
                 f"only in rule {sorted(set(want) - set(poly.site_no))}")
    print(f"{len(poly)} polygons to rebuild")

    full = open_grid()
    print("grid:", dict(full.sizes))

    # ---- CHECK against the pipeline's own catchment forcing (known positive)
    if a.check_n > 0:
        cat = gpd.read_file(SPATIAL / "core_domain_catchments.gpkg")
        cat_ids = cat.cat_id.tolist()
        cat_dates = np.load(CATF / "dates.npy").astype("datetime64[D]")
        pick = cat.assign(_a=cat.to_crs(3338).area).sort_values("_a", ascending=False)
        _, _, _, empty = weights(full, cat, "cat_id", allow_empty=True)
        pick = pick[~pick.cat_id.isin(empty)]
        pick = pd.concat([pick.head(a.check_n // 2),
                          pick.iloc[a.check_n // 2:].sample(a.check_n - a.check_n // 2, random_state=0)])
        Wc, nlat, nlon = weights(full, pick, "cat_id")
        yrs = [1990, 2015]
        mc, dc = basin_means(full, Wc, nlat, nlon, years=yrs)
        pos = [cat_ids.index(c) for c in pick.cat_id]
        sel = np.isin(cat_dates, dc)
        worst = 0.0
        print(f"\nCHECK: {len(pick)} fabric catchments, years {yrs}, vs catchment_forcing/*.npy")
        for v in VARS:
            ref = np.load(CATF / f"{v}.npy", mmap_mode="r")
            if ref.shape[0] != len(cat_ids):
                ref = ref.T
            r = np.asarray(ref[pos][:, sel], dtype=np.float64)
            d = np.nanmax(np.abs(r - mc[v])) / max(np.nanmax(np.abs(r)), 1e-12)
            worst = max(worst, d)
            print(f"  {v:36s} max rel diff {d:.2e}")
        if worst > 1e-4:
            sys.exit(f"CHECK FAILED (worst {worst:.2e}): this code does not reproduce the "
                     f"pipeline's catchment forcing. Nothing written.")
        print("CHECK PASSED\n")

    W, nlat, nlon = weights(full, poly, "site_no")
    print("cells per polygon:", np.diff(W.indptr).tolist())
    res, dates = basin_means(full, W, nlat, nlon)
    jul = pd.DatetimeIndex(dates).month == 7
    pet_jul = float(np.nanmean(res["potential_evaporation_sum"][:, jul]))
    print(f"PET July mean (m/d, after flip): {pet_jul:+.5f}")
    if pet_jul <= 0:
        sys.exit("PET sign wrong after flip; nothing written")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, site_no=np.array(poly.site_no.tolist()), dates=dates, **res)
    print(f"wrote {a.out}: {len(poly)} gauges x {len(dates)} days ({dates[0]} .. {dates[-1]})")


def load_new(a):
    z = np.load(a.out, allow_pickle=False)
    sites = z["site_no"].tolist()
    dates = pd.DatetimeIndex(z["dates"])
    return sites, dates, z


def new_frame(z, i, dates):
    return pd.DataFrame({col: fn(np.asarray(z[raw][i], dtype=np.float64)) for col, (raw, fn) in CONV.items()},
                        index=dates)


def do_preview(a):
    sites, dates, z = load_new(a)
    rows = []
    for i, s in enumerate(sites):
        f = TS / SUB / f"{SUB}_{s}.csv"
        old = pd.read_csv(f, index_col="date", parse_dates=True)
        new = new_frame(z, i, dates).reindex(old.index)
        row = {"site_no": s}
        for col, short in [("total_precipitation_sum", "P"), ("temperature_2m_mean", "T"),
                           ("snow_depth_water_equivalent_mean", "SWE"),
                           ("potential_evaporation_sum_ERA5_LAND", "PET")]:
            o, n = old[col], new[col]
            ok = o.notna() & n.notna()
            if short == "T":
                row["dT_C"] = float((n[ok] - o[ok]).mean())
            else:
                row[f"{short}_ratio"] = float(n[ok].sum() / o[ok].sum()) if o[ok].sum() else np.nan
            row[f"{short}_corr"] = float(np.corrcoef(o[ok], n[ok])[0, 1])
        row["new_nan_days"] = int((new.total_precipitation_sum.isna() & old.total_precipitation_sum.notna()).sum())
        rows.append(row)
    t = pd.DataFrame(rows)
    with pd.option_context("display.width", 200):
        print(t.round(3).to_string(index=False))


def do_apply(a):
    sites, dates, z = load_new(a)
    BACKUP = TS / "_backup_polygon_rule_v1" / SUB
    BACKUP.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(sites):
        f = TS / SUB / f"{SUB}_{s}.csv"
        b = BACKUP / f.name
        if b.exists():
            print(f"skip {s}: backup exists (already applied)")
            continue
        old = pd.read_csv(f, index_col="date", parse_dates=True)
        new = new_frame(z, i, dates)
        missing = old.index.difference(new.index)
        if len(missing):
            sys.exit(f"{s}: {len(missing)} CSV dates not covered by new forcing (first {missing[0]}); stopping")
        out = old.copy()
        for col in CONV:
            if col not in out.columns:
                sys.exit(f"{s}: column {col} missing from CSV; stopping")
            out[col] = new[col].reindex(out.index).values
        assert out["streamflow"].equals(old["streamflow"])
        shutil.copy2(f, b)
        tmp = f.with_suffix(".csv.tmp")
        out.to_csv(tmp)
        os.replace(tmp, f)
        print(f"applied {s}")
    print(f"backups in {BACKUP}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["compute", "preview", "apply"])
    ap.add_argument("--rule", default="data/protocol/basin_polygon_rule_v1.csv")
    ap.add_argument("--polygons", default="data/spatial/usgs_ref_polygons_v1.gpkg")
    ap.add_argument("--out", default="data/forcing_polygon_v1/polygon_forcing_v1.npz")
    ap.add_argument("--check-n", type=int, default=20)
    a = ap.parse_args()
    {"compute": do_compute, "preview": do_preview, "apply": do_apply}[a.mode](a)


if __name__ == "__main__":
    main()
