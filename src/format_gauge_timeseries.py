#!/usr/bin/env python
"""
format_gauge_timeseries.py -- turn the extended gauge_forcing matrices into
Caravan-schema timeseries CSVs, append-only.

Replaces the notebook-06 formatting cells with a reproducible script, so the
same path can be reused for the SWOT forward run.

Two modes:

  --mode check   regenerate the period the existing CSVs already cover and diff
                 against them, column by column. Nothing is written. This is
                 what proves the unit conversions here match the ones the
                 stored files were built with.

  --mode append  write the rows after each CSV's current last date, leaving
                 every existing row untouched. Refuses to run unless the check
                 passes first for that basin.

Discharge over the new period is written as NaN unless --streamflow-dir gives a
csv per basin with date,streamflow. NaN targets are fine for producing
streamflow_sim, but NH warns (and can drop basins) during validation, so the
forward run should call nh-run evaluate directly with explicit dates rather
than going through eval_alaska.py.

Example
-------
python src/format_gauge_timeseries.py --mode check
python src/format_gauge_timeseries.py --mode check --basins akmaritime_15008000
python src/format_gauge_timeseries.py --mode append
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AF = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/alaska_forcing")
GOUT = AF / "gauge_forcing"
CU = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN/caravan_unified")
TS = CU / "timeseries" / "csv"

DATASET = "akmaritime"

# Caravan column  <-  (gauge_forcing matrix, conversion)
# The conversions marked INFERRED were not visible in the notebook grep and are
# what --mode check exists to confirm.
CONVERSIONS = {
    "total_precipitation_sum":            ("total_precipitation_sum", 1000.0, 0.0),      # INFERRED m->mm
    "temperature_2m_mean":                ("temperature_2m", 1.0, -273.15),              # K->C
    "temperature_2m_min":                 ("temperature_2m_min", 1.0, -273.15),          # INFERRED K->C
    "temperature_2m_max":                 ("temperature_2m_max", 1.0, -273.15),          # INFERRED K->C
    "dewpoint_temperature_2m_mean":       ("dewpoint_temperature_2m", 1.0, -273.15),     # K->C
    "potential_evaporation_sum_ERA5_LAND": ("potential_evaporation_sum", 1000.0, 0.0),   # m->mm, already +flipped
    "snow_depth_water_equivalent_mean":   ("snow_depth_water_equivalent", 1000.0, 0.0),  # m->mm
    "surface_pressure_mean":              ("surface_pressure", 1 / 1000.0, 0.0),         # Pa->kPa
    "surface_net_solar_radiation_mean":   ("surface_net_solar_radiation_sum", 1 / 86400.0, 0.0),
    "surface_net_thermal_radiation_mean": ("surface_net_thermal_radiation_sum", 1 / 86400.0, 0.0),
    "u_component_of_wind_10m_mean":       ("u_component_of_wind_10m", 1.0, 0.0),
    "v_component_of_wind_10m_mean":       ("v_component_of_wind_10m", 1.0, 0.0),
    "volumetric_soil_water_layer_1_mean": ("volumetric_soil_water_layer_1", 1.0, 0.0),
    "volumetric_soil_water_layer_2_mean": ("volumetric_soil_water_layer_2", 1.0, 0.0),
    "volumetric_soil_water_layer_3_mean": ("volumetric_soil_water_layer_3", 1.0, 0.0),
    "volumetric_soil_water_layer_4_mean": ("volumetric_soil_water_layer_4", 1.0, 0.0),
}

TOL = 1e-4          # CSVs are round-tripped through text; exact equality is not expected


def load_matrices():
    dates = pd.to_datetime(np.load(GOUT / "dates.npy"))
    mats = {}
    for _, (src, _, _) in CONVERSIONS.items():
        p = GOUT / f"{src}.npy"
        if not p.exists():
            sys.exit(f"missing matrix: {p}")
        mats[src] = np.load(p, mmap_mode="r")
    man = pd.read_csv(GOUT / "gauge_manifest.csv", dtype={"gauge_id": str})
    n_na = int(man["gauge_id"].isna().sum())
    if n_na:
        print(f"WARNING: gauge_manifest has {n_na} rows with no gauge_id; ignored")
        man = man[man["gauge_id"].notna()].copy()
    man["gauge_id"] = man["gauge_id"].astype(str).str.strip()
    dup = man["gauge_id"].duplicated(keep=False)
    if dup.any():
        print(f"WARNING: gauge_manifest has {int(dup.sum())} duplicated gauge_id rows: "
              f"{sorted(man.loc[dup, 'gauge_id'].unique())}")
        print("  the FIRST row for each id is used")
    row_of = {g: i for i, g in reversed(list(enumerate(man["gauge_id"])))}
    return dates, mats, row_of


def build_frame(row: int, dates, mats, cols) -> pd.DataFrame:
    out = pd.DataFrame(index=dates)
    out.index.name = "date"
    for col in cols:
        if col not in CONVERSIONS:
            out[col] = np.nan          # streamflow and anything else the schema carries
            continue
        src, scale, offset = CONVERSIONS[col]
        out[col] = np.asarray(mats[src][row, :], dtype=np.float64) * scale + offset
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["check", "append"], default="check")
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--basins", nargs="*", default=None,
                    help="limit to these basin ids (default: every CSV in the dataset dir)")
    ap.add_argument("--streamflow-dir", type=Path, default=None,
                    help="optional dir of <basin>.csv with date,streamflow for the new period")
    ap.add_argument("--tol", type=float, default=TOL)
    a = ap.parse_args()

    ts_dir = TS / a.dataset
    if not ts_dir.exists():
        sys.exit(f"no timeseries dir: {ts_dir}")

    dates, mats, row_of = load_matrices()
    print(f"matrices: {dates.min().date()} -> {dates.max().date()} ({len(dates)} days)")

    files = sorted(ts_dir.glob("*.csv"))
    if a.basins:
        want = set(a.basins)
        files = [f for f in files if f.stem in want]
    print(f"{len(files)} basin files in {ts_dir}\n")

    n_ok = n_bad = n_skip = n_written = 0
    worst = []

    for f in files:
        basin = f.stem
        bare = basin.split("_", 1)[-1]
        row = row_of.get(bare, row_of.get(basin))
        if row is None:
            print(f"{basin:<28} SKIP  not in gauge_manifest")
            n_skip += 1
            continue

        old = pd.read_csv(f, parse_dates=["date"]).set_index("date")
        cols = old.columns.tolist()
        new = build_frame(row, dates, mats, cols)

        overlap = old.index.intersection(new.index)
        if len(overlap) == 0:
            print(f"{basin:<28} SKIP  no overlapping dates")
            n_skip += 1
            continue

        diffs = {}
        for c in cols:
            if c not in CONVERSIONS:
                continue
            o = old.loc[overlap, c].to_numpy(dtype=float)
            w = new.loc[overlap, c].to_numpy(dtype=float)
            both = np.isfinite(o) & np.isfinite(w)
            if both.sum() == 0:
                continue
            diffs[c] = float(np.max(np.abs(o[both] - w[both])))

        bad = {c: d for c, d in diffs.items() if d > a.tol}
        if bad:
            n_bad += 1
            worst.append((basin, bad))
            print(f"{basin:<28} MISMATCH  " +
                  "  ".join(f"{c}={d:.3e}" for c, d in sorted(bad.items())[:3]))
            continue

        n_ok += 1
        if a.mode == "check":
            continue

        tail = new.loc[new.index > old.index.max()]
        if tail.empty:
            continue

        if a.streamflow_dir is not None:
            q = a.streamflow_dir / f"{basin}.csv"
            if q.exists():
                qd = pd.read_csv(q, parse_dates=["date"]).set_index("date")["streamflow"]
                tail = tail.copy()
                tail["streamflow"] = qd.reindex(tail.index)

        merged = pd.concat([old, tail[cols]])
        merged.to_csv(f)
        n_written += 1
        if n_written <= 3:
            print(f"{basin:<28} appended {len(tail)} rows -> {merged.index.max().date()}")

    print(f"\nmatched: {n_ok}   mismatched: {n_bad}   skipped: {n_skip}")
    if a.mode == "append":
        print(f"written: {n_written}")
    if n_bad:
        print("\nCONVERSIONS DO NOT MATCH THE STORED FILES for "
              f"{n_bad} basin(s). Do not append. Columns implicated:")
        allcols = {}
        for _, bad in worst:
            for c, d in bad.items():
                allcols[c] = max(allcols.get(c, 0.0), d)
        for c, d in sorted(allcols.items(), key=lambda kv: -kv[1]):
            src, scale, offset = CONVERSIONS[c]
            print(f"  {c:<40} maxdiff={d:.3e}   (from {src}, x{scale}, {offset:+})")
        sys.exit(1)


if __name__ == "__main__":
    main()
