#!/usr/bin/env python
"""Add streamflow record coverage (train vs test window) to the share lists.

For each basin it finds the Caravan time-series file (csv or netcdf) by basin_id,
counts days with observed streamflow, and adds:
  first_obs, last_obs        first/last date with streamflow
  days_train, days_test      observed days in WY1982-2010 and WY2011-2024
  years_test                 days_test / 365.25
  has_test_data              >= 365 observed days in the test window

  python src/add_record_coverage.py

Reads  data/protocol/share_ak_eval_basins_v4.csv, share_north_donors_v4_dedup.csv
Writes the same names with _coverage.csv, and prints a summary.
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

TRAIN = ("1981-10-01", "2010-09-30")  # WY1982-2010
TEST = ("2010-10-01", "2024-09-30")   # WY2011-2024


def index_timeseries(roots):
    """Map file stem -> path for every per-basin time-series file under the roots."""
    idx = {}
    for root in roots:
        found = {}
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            for f in filenames:
                p = Path(dirpath) / f
                if p.suffix in (".csv", ".nc"):
                    # prefer csv; first found wins otherwise
                    if p.stem not in found or (p.suffix == ".csv" and found[p.stem].suffix != ".csv"):
                        found[p.stem] = p
        for k, v in found.items():  # earlier roots win
            idx.setdefault(k, v)
    return idx


def read_q(path, qcol):
    if path.suffix == ".csv":
        t = pd.read_csv(path, usecols=lambda c: c in ("date", qcol), parse_dates=["date"])
        return t.set_index("date")[qcol] if qcol in t else None
    import xarray as xr
    with xr.open_dataset(path) as ds:
        if qcol not in ds:
            return None
        tdim = "date" if "date" in ds.dims else list(ds.dims)[0]
        return ds[qcol].to_series().rename_axis("date")


def coverage(q):
    q = q.dropna()
    if q.empty:
        return dict(first_obs="", last_obs="", days_train=0, days_test=0)
    tr = q.loc[TRAIN[0]:TRAIN[1]]
    te = q.loc[TEST[0]:TEST[1]]
    return dict(first_obs=str(q.index.min().date()), last_obs=str(q.index.max().date()),
                days_train=len(tr), days_test=len(te))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--timeseries", nargs="+", default=[
        "/uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN/caravan_unified/timeseries",
        "/uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN"],
        help="folders searched for <basin_id>.csv / .nc (earlier folders win)")
    p.add_argument("--qcol", default="streamflow")
    p.add_argument("--files", nargs="+", default=[
        "data/protocol/share_ak_eval_basins_v4.csv",
        "data/protocol/share_north_donors_v4_dedup.csv"])
    a = p.parse_args()

    print("Indexing time-series files ...")
    idx = index_timeseries(a.timeseries)
    print(f"  {len(idx)} files indexed")
    if not idx:
        sys.exit("ERROR: no time-series files found; pass --timeseries with the right folder")

    for f in a.files:
        d = pd.read_csv(f, dtype=str)
        if "basin_id" not in d:  # AK eval list has site_no only
            d.insert(0, "basin_id", "akmaritime_" + d["site_no"])
        rows, missing = [], []
        for bid in d["basin_id"]:
            path = idx.get(bid)
            q = read_q(path, a.qcol) if path is not None else None
            if q is None:
                missing.append(bid)
                rows.append(dict(first_obs="", last_obs="", days_train="", days_test=""))
            else:
                rows.append(coverage(q))
        c = pd.DataFrame(rows)
        d = pd.concat([d.reset_index(drop=True), c], axis=1)
        dt = pd.to_numeric(d["days_test"], errors="coerce")
        d["years_test"] = (dt / 365.25).round(1)
        d["has_test_data"] = dt >= 365
        out = f.replace(".csv", "_coverage.csv")
        d.to_csv(out, index=False)
        print(f"\n{f} -> {out}")
        print(f"  basins: {len(d)}; file not found / no '{a.qcol}': {len(missing)}")
        if missing:
            print("  e.g. " + ", ".join(missing[:8]))
        print(f"  with >= 1 yr of test-window (WY2011-2024) data: {int(d['has_test_data'].sum())}")
        print(f"  median years in test window: {d['years_test'].median()}")


if __name__ == "__main__":
    main()
