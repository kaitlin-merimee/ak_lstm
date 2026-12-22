#!/usr/bin/env python
"""field_inputs.py -- forcing + static attributes for the field basins, as a new Caravan sub-dataset `akfield` (step 3).

Reuses the code that built the evaluation gauges' inputs, so field sites are processed the same way:
  forcing  rebuild_polygon_forcing.py (coverage-weighted ERA5-Land; checked against catchment_forcing first)
  statics  rebuild_hydroatlas_attrs.py (Caravan's polygon aggregation of BasinATLAS level 12)
streamflow is NaN. Only NEW files are written (timeseries/csv/akfield, attributes/akfield); no existing dataset changes.
Also writes data/field2026/field_basins.txt (akfield + akmaritime IDs, for the forward run).

  python src/field_inputs.py --check-n 20              # compute + write
Basins with verdict 'redelineate' are included by default so you can see them, and marked in the comparison. Use
--drop-bad to leave them out.
"""
import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rebuild_hydroatlas_attrs as HA  # noqa: E402
import rebuild_polygon_forcing as PF  # noqa: E402

H = Path("/uufs/chpc.utah.edu/common/home")


def first(*c):
    for p in c:
        if Path(p).exists():
            return Path(p)
    raise SystemExit(f"none of these exist: {[str(x) for x in c]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/field2026")
    ap.add_argument("--caravan", default=None)
    ap.add_argument("--forcing", default=None, help="alaska_forcing folder")
    ap.add_argument("--lev12", default=None)
    ap.add_argument("--first-year", type=int, default=2022, help="the 2024-10 start needs 365 days before it; 1980 for all")
    ap.add_argument("--need-until", default="2026-09-06", help="forcing must be complete up to here")
    ap.add_argument("--check-n", type=int, default=20)
    ap.add_argument("--config", default="configs/donor_v4/fcast_s42/strat_S0_global_all.yml", help="model whose inputs must be covered")
    ap.add_argument("--drop-bad", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    D = Path(a.dir)
    cu = Path(a.caravan) if a.caravan else first(H / "johnsonrc-group2/CARAVAN/caravan_unified")
    af = Path(a.forcing) if a.forcing else first(H / "johnsonrc-group2/alaska_forcing", H / "johnsonrc-group1/alaska_forcing")
    lev = a.lev12 or first(H / "johnsonrc-group2/alaska_spatial/BasinATLAS_v10_lev12_AK.gpkg",
                           H / "johnsonrc-group1/alaska_spatial/BasinATLAS_v10_lev12_AK.gpkg")
    PF.FORC, PF.OUT_E, PF.CATF = af / "era5_daily_gee", af / "era5_daily_gee_east", af / "catchment_forcing"
    tsd, atd = cu / "timeseries/csv/akfield", cu / "attributes/akfield"
    if tsd.exists() and any(tsd.iterdir()) and not a.overwrite:
        raise SystemExit(f"{tsd} already has files; use --overwrite to rebuild akfield")

    B = gpd.read_file(D / "field_basins.gpkg")
    if a.drop_bad:
        B = B[B.verdict != "redelineate"]
    B = B[B.geometry.notna()].reset_index(drop=True)
    print(f"{len(B)} field basins; forcing {af}")

    full = PF.open_grid()
    last = pd.Timestamp(full.time.values[-1])
    print("ERA5-Land grid", dict(full.sizes), "ends", last.date())
    if last < pd.Timestamp("2026-08-31"):
        print("WARNING: forcing ends before the last measurement (Aug 30); extend it with extend_era5.py first")
    if a.check_n:  # same code vs the existing catchment forcing: must reproduce it
        cat = gpd.read_file("data/spatial/core_domain_catchments.gpkg")
        ids = cat.cat_id.tolist()
        dates = np.load(PF.CATF / "dates.npy").astype("datetime64[D]")
        pick = cat.assign(_a=cat.to_crs(3338).area).nlargest(a.check_n, "_a")
        W, nlat, nlon = PF.weights(full, pick, "cat_id")
        have = pd.Series(pd.DatetimeIndex(np.intersect1d(dates, full.time.values.astype("datetime64[D]"))).year).value_counts()
        have = have[have >= 365].index
        if not len(have):
            raise SystemExit("no full year shared by the grid and catchment_forcing; cannot run the check")
        yr = 2015 if 2015 in have else int(max(have))
        m, dc = PF.basin_means(full, W, nlat, nlon, years=[yr])
        pos, sel, worst = [ids.index(c) for c in pick.cat_id], np.isin(dates, dc), 0
        if not sel.any():
            raise SystemExit("check has no overlapping dates; stopping")
        for v in PF.VARS:
            r = np.load(PF.CATF / f"{v}.npy", mmap_mode="r")
            r = np.asarray((r if r.shape[0] == len(ids) else r.T)[pos][:, sel], float)
            worst = max(worst, float(np.nanmax(np.abs(r - m[v])) / max(np.nanmax(np.abs(r)), 1e-12)))
        print(f"CHECK vs catchment_forcing, {yr}: worst relative difference {worst:.1e}")
        if not worst < 1e-4:
            raise SystemExit("CHECK FAILED: not the same method as the existing forcing. Nothing written.")

    W, nlat, nlon = PF.weights(full, B[["basin_id", "geometry"]], "basin_id")
    res, dates = PF.basin_means(full, W, nlat, nlon, years=range(a.first_year, last.year + 1))
    dates = pd.DatetimeIndex(dates)
    must = dates <= pd.Timestamp(a.need_until)
    # small coastal basins can sit entirely in ERA5-Land's empty ocean cells: use land cells within 10, then 20 km
    borrowed = {}
    for km in (10, 20):
        bad = [i for i in range(len(B)) if any(np.isnan(res[v][i][must]).any() for v in PF.VARS)]
        if not bad:
            break
        G = B.loc[bad, ["basin_id", "geometry"]].to_crs(3338)
        G["geometry"] = G.buffer(km * 1000)
        W2, nlat, nlon = PF.weights(full, G, "basin_id")
        r2, _ = PF.basin_means(full, W2, nlat, nlon, years=range(a.first_year, last.year + 1))
        for k, i in enumerate(bad):
            borrowed[B.basin_id[i]] = km
            for v in PF.VARS:
                res[v][i] = r2[v][k]
    if borrowed:
        print("NOTE: no ERA5-Land land cell inside these basins; forcing taken from land within N km:", borrowed)
    keep = np.array([not any(np.isnan(res[v][i][must]).any() for v in PF.VARS) for i in range(len(B))])
    if not keep.all():
        print("DROPPED, no forcing even within 20 km:", B.basin_id[~keep].tolist())
        B = B[keep].reset_index(drop=True); res = {v: res[v][keep] for v in PF.VARS}
    good = np.all([np.isfinite(res[v]).all(axis=0) for v in PF.VARS], axis=0)
    dates, res = dates[good], {v: res[v][:, good] for v in PF.VARS}
    if np.nanmean(res["potential_evaporation_sum"][:, dates.month == 7]) <= 0:
        raise SystemExit("PET sign is wrong; nothing written")

    cfg = yaml.safe_load(open(a.config))
    tmpl = pd.read_csv(next((cu / "timeseries/csv/akmaritime").glob("*.csv")), nrows=2)
    cols = [c for c in tmpl.columns if c != "date"]
    dyn = cfg["dynamic_inputs"]
    dyn = [x for v in dyn.values() for x in v] if isinstance(dyn, dict) else dyn
    miss = [c for c in dyn if c not in PF.CONV]
    if miss:
        raise SystemExit(f"model inputs this script does not build: {miss}")
    frames = {}
    for i, b in enumerate(B.basin_id):
        f = PF.new_frame(res, i, dates).reindex(columns=cols)
        f.index.name = "date"
        if f[dyn].isna().any().any():
            raise SystemExit(f"{b}: missing forcing values in {f[dyn].columns[f[dyn].isna().any()].tolist()}")
        frames[b] = f

    # statics on the same polygons
    aold = pd.read_csv(cu / "attributes/akmaritime/attributes_hydroatlas_akmaritime.csv", nrows=1).columns.tolist()
    attrs = [c for c in aold if c not in ("gauge_id", "area_fraction_used_for_aggregation")]
    g = B.to_crs(HA.EQUAL_AREA).rename(columns={"basin_id": "site_no"})[["site_no", "geometry"]]
    L = gpd.read_file(lev, bbox=g).to_crs(HA.EQUAL_AREA)
    S = HA.aggregate(g, L, attrs)
    low = S[S.area_fraction_used_for_aggregation < 0.98]
    if len(low):
        print("WARNING: BasinATLAS covers < 98% of:", low.site_no.tolist())
    S = S.rename(columns={"site_no": "gauge_id"}).reindex(columns=aold)
    need = cfg.get("static_attributes") or []
    bad = [c for c in need if c not in S.columns]
    if bad:
        raise SystemExit(f"static attributes not built: {bad}")
    lost = S.gauge_id[S[need].isna().any(axis=1)].tolist() + [b for b in B.basin_id if b not in set(S.gauge_id)]
    if lost:
        print("DROPPED, missing static attributes:", lost)
        S = S[~S.gauge_id.isin(lost)]; B = B[~B.basin_id.isin(lost)]; frames = {b: f for b, f in frames.items() if b not in lost}

    tsd.mkdir(parents=True, exist_ok=True); atd.mkdir(parents=True, exist_ok=True)
    for b, f in frames.items():
        f.to_csv(tsd / f"{b}.csv")
    S.to_csv(atd / "attributes_hydroatlas_akfield.csv", index=False)
    P = pd.read_csv(D / "field_points.csv")
    gauged = sorted(P[P.basin_id.str.startswith("akmaritime_")].basin_id.unique())
    (D / "field_basins.txt").write_text("\n".join(B.basin_id.tolist() + gauged) + "\n")
    print(f"wrote {len(frames)} CSVs ({dates[0].date()} to {dates[-1].date()}) and attributes to akfield;",
          f"{D}/field_basins.txt has {len(B)} new + {len(gauged)} gauged basins")
    aug = [c for c in ("total_precipitation_sum", "temperature_2m_mean", "snow_depth_water_equivalent_mean") if c in cols]
    print("\nAugust 2026 means, to eyeball:")
    print(pd.DataFrame({b: f.loc["2026-08", aug].mean() for b, f in frames.items()}).T.round(2)
          .join(S.set_index("gauge_id")[[c for c in ("ele_mt_sav", "gla_pc_sse") if c in S]].round(1)).to_string())


if __name__ == "__main__":
    main()
