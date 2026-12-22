#!/usr/bin/env python
"""
extend_era5.py -- extend the ERA5-Land daily forcing from 2024-12-31 through
the latest available date (~2026-09-10), reusing notebook 04's pipeline exactly.

Every stage is resumable: existing yearly files are skipped, so only 2025 and
2026 are computed. The aggregation weights (W) are rebuilt from the same
sample grid, so area weighting is unchanged.

Stages (run with --stage, or --stage all):
    pull      GEE -> yearly .nc for the main grid AND the east strip
    catch     yearly .nc -> catforce_{yr}.npz  (catchment means)
    assemble  npz -> catchment_forcing/*.npy   (rewrites all 16, ~8 GB transient)
    gauge     catchment_forcing -> gauge_forcing/*.npy via the saved A matrix
    verify    date range, PET sign, overlap against the backup

BEFORE RUNNING: back up gauge_forcing so the overlap test has something to
compare against (144 MB):
    cp -r .../alaska_forcing/gauge_forcing .../alaska_forcing/gauge_forcing_pre2026

PET: the npy files hold metres/day; nb06 multiplies by 1000. The current July
mean is +0.0039 (positive = demand), which is correct. This script applies the
SAME FLIP_PET=True convention at assembly and does NOT apply a second flip.
Verify the sign after assembling and do not flip again if it is positive.
"""

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- constants
AF = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/alaska_forcing")
FORC = AF / "era5_daily_gee"
OUT_E = AF / "era5_daily_gee_east"
TMP = AF / "catchment_yearly"
OUT = AF / "catchment_forcing"
GOUT = AF / "gauge_forcing"
SPATIAL = "/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm/data/spatial"

EE_PROJECT = "alaska-487704"
EE_URL = "https://earthengine-highvolume.googleapis.com"

# main grid (nb04 In[11]) and east strip (nb04 In[30])
RES = 0.1
MAIN_BBOX = (-170.0, 51.0, -129.0, 72.0)     # W, S, E, N
EAST_BBOX = (-129.0, 54.0, -126.0, 62.0)

VARS = ["total_precipitation_sum", "temperature_2m", "temperature_2m_min",
        "temperature_2m_max", "potential_evaporation_sum",
        "snow_depth_water_equivalent", "dewpoint_temperature_2m",
        "surface_net_solar_radiation_sum", "surface_net_thermal_radiation_sum",
        "surface_pressure", "u_component_of_wind_10m", "v_component_of_wind_10m",
        "volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2",
        "volumetric_soil_water_layer_3", "volumetric_soil_water_layer_4"]
BANDS = VARS                  # CONFIRM against nb04's BANDS before running
FLIP_PET = True

END_DATE = "2026-09-11"       # exclusive in filterDate
YEARS = range(1980, 2027)


# ---------------------------------------------------------------- stage: pull
def stage_pull():
    import ee
    import xarray as xr

    ee.Initialize(project=EE_PROJECT, opt_url=EE_URL)
    ic = (ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
          .filterDate("1980-01-01", END_DATE)
          .select(BANDS))

    latest = pd.to_datetime(ic.aggregate_max("system:time_start").getInfo(), unit="ms")
    print(f"collection latest image: {latest}")

    enc = {v: {"zlib": True, "complevel": 4} for v in BANDS}

    for label, bbox, outdir, stem in (
        ("main", MAIN_BBOX, FORC, "era5land_daily_AK"),
        ("east", EAST_BBOX, OUT_E, "era5land_daily_AKeast"),
    ):
        w, s, e, n = bbox
        ncols = round((e - w) / RES)
        nrows = round((n - s) / RES)
        crs_transform = (RES, 0.0, w, 0.0, -RES, n)

        ds = xr.open_dataset(
            ic, engine="ee", crs="EPSG:4326",
            crs_transform=crs_transform,
            shape_2d=(ncols, nrows),          # (lon, lat) -- the SWAPPED form nb04 used
            io_chunks={"time": 48},
            request_byte_limit=33_554_432,
        )
        ds = ds.rename({"x": "lon", "y": "lat"}).transpose("time", "lat", "lon")
        print(f"\n{label}: {dict(ds.sizes)}")
        print(f"  lon {float(ds.lon.min()):.2f}..{float(ds.lon.max()):.2f}  "
              f"lat {float(ds.lat.min()):.2f}..{float(ds.lat.max()):.2f}")

        outdir.mkdir(exist_ok=True)
        for yr in YEARS:
            f = outdir / f"{stem}_{yr}.nc"
            if f.exists():
                continue
            sub = ds.sel(time=slice(f"{yr}-01-01", f"{yr}-12-31"))
            if sub.sizes.get("time", 0) == 0:
                print(f"  {yr}: no data, stopping")
                break
            sub.to_netcdf(f, encoding=enc)
            print(f"  wrote {f.name} ({sub.sizes['time']} days)")
    print("\npull done")


# --------------------------------------------------------------- stage: catch
def stage_catch():
    import geopandas as gpd
    import scipy.sparse as sp
    import xarray as xr
    from exactextract import exact_extract
    from exactextract.raster import NumPyRasterSource

    main = xr.open_mfdataset(sorted(FORC.glob("*.nc")), combine="by_coords")
    east = xr.open_mfdataset(sorted(OUT_E.glob("*.nc")), combine="by_coords")
    print("main time:", main.sizes["time"], "east time:", east.sizes["time"])
    if main.sizes["time"] != east.sizes["time"]:
        sys.exit("main and east cover different periods -- rerun --stage pull")

    east2 = east.sel(lon=east.lon > main.lon.max())
    east2 = east2.reindex(lat=main.lat, method="nearest", tolerance=1e-6)
    full = xr.concat([main, east2], dim="lon").sortby("lon")

    lat, lon = full.lat.values, full.lon.values
    samp = full.isel(time=0).load()
    arr = samp["temperature_2m"].values
    nlat, nlon = arr.shape

    gdf = gpd.read_file(f"{SPATIAL}/core_domain_catchments.gpkg").to_crs(4326)
    basins = gdf.cat_id.tolist()
    bidx = {c: i for i, c in enumerate(basins)}

    def to_long(c):
        if c.cell_id.apply(lambda v: np.ndim(v) > 0).any():
            return pd.concat(
                [pd.DataFrame({"cat_id": r.cat_id,
                               "cell_id": np.asarray(r.cell_id),
                               "coverage": np.asarray(r.coverage)})
                 for _, r in c.iterrows()], ignore_index=True)
        return c[["cat_id", "cell_id", "coverage"]]

    rast = NumPyRasterSource(arr,
                             xmin=lon.min() - RES / 2, xmax=lon.max() + RES / 2,
                             ymin=lat.min() - RES / 2, ymax=lat.max() + RES / 2,
                             srs_wkt="EPSG:4326")
    cov = exact_extract(rast, gdf, ["cell_id", "coverage"],
                        include_cols=["cat_id"], output="pandas")
    long = to_long(cov)
    long = long[long.coverage > 0]
    W = sp.csr_matrix((long.coverage.to_numpy(),
                       (long.cat_id.map(bidx).to_numpy(),
                        long.cell_id.astype(int).to_numpy())),
                      shape=(len(basins), nlat * nlon))
    zero = int((np.asarray(W.sum(1)).ravel() == 0).sum())
    print("W:", W.shape, "| zero basins:", zero, "(expect ~17 ocean)")

    s0 = full.isel(time=0).load()
    masks, norms = {}, {}
    for v in VARS:
        m = np.isfinite(s0[v].values).ravel().astype(float)
        n = np.asarray(W.multiply(m).sum(1)).ravel()
        n[n == 0] = np.nan
        masks[v], norms[v] = m, n

    TMP.mkdir(exist_ok=True)
    for yr in YEARS:
        out = TMP / f"catforce_{yr}.npz"
        if out.exists():
            continue
        ds = full.sel(time=slice(f"{yr}-01-01", f"{yr}-12-31")).load()
        T = ds.sizes["time"]
        if T == 0:
            print(f"  {yr}: no data, stopping")
            break
        d = ds.time.values
        block = {}
        for v in VARS:
            data = np.nan_to_num(ds[v].values.reshape(T, -1), nan=0.0)
            block[v] = ((W.multiply(masks[v]) @ data.T) / norms[v][:, None]).astype(np.float32)
        ds.close()
        np.savez(out, dates=d.astype("datetime64[D]"), **block)
        print(f"  wrote catforce_{yr}.npz ({T} days)")
        del block
        gc.collect()
    print("catch done")


# ------------------------------------------------------------ stage: assemble
def stage_assemble():
    files = sorted(TMP.glob("catforce_*.npz"))
    print(len(files), "yearly files")
    dates = pd.to_datetime(np.concatenate([np.load(f)["dates"] for f in files]))
    print("dates:", dates.min().date(), "->", dates.max().date(), f"({len(dates)})")
    if not dates.is_monotonic_increasing or dates.duplicated().any():
        sys.exit("dates are not clean -- check for a duplicate or out-of-order year file")

    OUT.mkdir(exist_ok=True)
    np.save(OUT / "dates.npy", dates.values.astype("datetime64[D]"))
    for v in VARS:
        mat = np.concatenate([np.load(f)[v] for f in files], axis=1).astype(np.float32)
        if v == "potential_evaporation_sum" and FLIP_PET:
            mat *= -1
        np.save(OUT / f"{v}.npy", mat)
        print("assembled", v, mat.shape)
        del mat
        gc.collect()
    print("assemble done ->", OUT)


# --------------------------------------------------------------- stage: gauge
def stage_gauge():
    import scipy.sparse as sp

    apath = GOUT / "rollup_A_gauge_by_catchment.npz"
    if not apath.exists():
        sys.exit(f"missing {apath} -- the gauge rollup matrix must be rebuilt in nb04")
    A = sp.load_npz(apath)
    print("A:", A.shape)

    GOUT.mkdir(exist_ok=True)
    np.save(GOUT / "dates.npy", np.load(OUT / "dates.npy"))
    for v in VARS:
        cat = np.load(OUT / f"{v}.npy")
        gmat = (A @ cat).astype(np.float32)
        np.save(GOUT / f"{v}.npy", gmat)
        print("rolled", v, gmat.shape)
        del cat, gmat
        gc.collect()
    print("gauge done ->", GOUT)


# -------------------------------------------------------------- stage: verify
def stage_verify(backup: Path | None):
    dates = pd.to_datetime(np.load(GOUT / "dates.npy"))
    print(f"dates: {dates.min().date()} -> {dates.max().date()}  ({len(dates)})")

    g = np.load(GOUT / "potential_evaporation_sum.npy", mmap_mode="r")
    jul = (dates.month == 7)
    pet = float(np.nanmean(np.asarray(g[:, jul])))
    print(f"PET July mean: {pet:+.6f}  ({'OK, positive' if pet > 0 else 'NEGATIVE -- wrong sign'})")

    t = np.load(GOUT / "temperature_2m.npy", mmap_mode="r")
    print(f"temperature_2m range: {float(np.nanmin(t)):.1f} .. {float(np.nanmax(t)):.1f} K")
    nan_rows = int((~np.isfinite(np.asarray(t[:, :10]))).any(axis=1).sum())
    print(f"all-NaN gauges (first 10 days): {nan_rows}")

    if backup is None:
        print("\nno --backup given; skipping the overlap test")
        return
    old_dates = pd.to_datetime(np.load(backup / "dates.npy"))
    n = len(old_dates)
    print(f"\noverlap test against {backup.name} ({n} days)")
    ok = True
    for v in VARS:
        o = np.load(backup / f"{v}.npy", mmap_mode="r")
        w = np.load(GOUT / f"{v}.npy", mmap_mode="r")
        if o.shape[0] != w.shape[0]:
            print(f"  {v}: GAUGE COUNT CHANGED {o.shape[0]} -> {w.shape[0]}")
            ok = False
            continue
        a = np.asarray(o[:, :n])
        b = np.asarray(w[:, :n])
        same = np.allclose(a, b, rtol=1e-5, atol=1e-6, equal_nan=True)
        maxdiff = float(np.nanmax(np.abs(a - b)))
        print(f"  {v:<42} identical={same}  maxdiff={maxdiff:.3e}")
        ok = ok and same
    print("\nOVERLAP TEST", "PASSED" if ok else "FAILED -- do not use the new data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["pull", "catch", "assemble", "gauge", "verify", "all"])
    ap.add_argument("--backup", type=Path, default=None,
                    help="pre-extension copy of gauge_forcing, for the overlap test")
    a = ap.parse_args()

    stages = (["pull", "catch", "assemble", "gauge", "verify"]
              if a.stage == "all" else [a.stage])
    for s in stages:
        print(f"\n{'=' * 60}\n{s}\n{'=' * 60}")
        if s == "pull":
            stage_pull()
        elif s == "catch":
            stage_catch()
        elif s == "assemble":
            stage_assemble()
        elif s == "gauge":
            stage_gauge()
        elif s == "verify":
            stage_verify(a.backup)


if __name__ == "__main__":
    main()
