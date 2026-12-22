#!/usr/bin/env python
"""make_transformed_target.py -- log / sqrt streamflow targets for NeuralHydrology.

NeuralHydrology has no target-transform option (custom_normalization only takes
centering / scaling). Instead we write the transformed series as an extra dynamic
feature via NH's `additional_feature_files` and train on it as the target:

    streamflow_log  = ln(max(q, 0) + eps)        back-transform: exp(y) - eps
    streamflow_sqrt = sqrt(max(q, 0))            back-transform: max(y, 0)**2

eps is ONE constant for every basin (mm/d), so the back-transform needs no
information from the target gauge -- required for ungauged (T0/T1) prediction.

The series are read with NH's own Caravan loader, so the values are exactly what
the other c3 runs trained on. The Caravan tree is not modified.

Every basin NH will ever load under these configs must be in the pickle (NH does
d[basin] and raises KeyError otherwise): train, validation, test lists of the
config, plus anything passed with --extra-lists (e.g. the prediction-domain list
before running ungauged inference). Basins without streamflow get an all-NaN column.

Usage (repo root, conda env):
  python src/make_transformed_target.py --config configs/c3/ablation/abl_c3_logq.yml \\
      --extra-lists data/basin_lists/v3b/maritime_eval_v3b.txt --eps 0.01
"""
import argparse
import datetime as dt
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def read_list(p):
    return [l.strip() for l in open(p) if l.strip() and not l.startswith("#")]


def get_loader():
    try:
        from neuralhydrology.datasetzoo.caravan import load_caravan_timeseries
        return load_caravan_timeseries
    except ImportError:
        return None


def load_fallback(data_dir, basin):
    sub = basin.split("_")[0]
    nc = data_dir / "timeseries" / "netcdf" / sub / f"{basin}.nc"
    csv = data_dir / "timeseries" / "csv" / sub / f"{basin}.csv"
    if nc.exists():
        import xarray as xr
        return xr.open_dataset(nc).to_dataframe()
    if csv.exists():
        return pd.read_csv(csv, index_col="date", parse_dates=["date"])
    raise FileNotFoundError(f"{nc} / {csv}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="any c3 config (for data_dir and basin lists)")
    ap.add_argument("--extra-lists", nargs="*", default=[])
    ap.add_argument("--eps", type=float, default=0.01, help="log offset, mm/d, same for all basins")
    ap.add_argument("--var", default="streamflow")
    ap.add_argument("--out-dir", default="data/transformed_targets")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    data_dir = Path(cfg["data_dir"])
    lists = [cfg[k] for k in ("train_basin_file", "validation_basin_file", "test_basin_file") if cfg.get(k)]
    lists += a.extra_lists
    basins, seen = [], set()
    for p in lists:
        for b in read_list(p):
            if b not in seen:
                seen.add(b); basins.append(b)
    train = set(read_list(cfg["train_basin_file"]))
    print(f"data_dir={data_dir}\nlists={lists}\n{len(basins)} unique basins")

    nh_load = get_loader()
    print("loader:", "neuralhydrology.load_caravan_timeseries" if nh_load else "fallback reader")
    logs, sqrts, missing, noq = {}, {}, [], []
    for i, b in enumerate(basins, 1):
        try:
            df = nh_load(data_dir, b) if nh_load else load_fallback(data_dir, b)
        except Exception as e:
            missing.append((b, str(e)[:120]))
            continue
        df.index = pd.DatetimeIndex(df.index, name="date")
        if a.var not in df.columns:
            noq.append(b)
            q = pd.Series(np.nan, index=df.index)
        else:
            q = df[a.var].astype("float64").clip(lower=0)
        logs[b] = pd.DataFrame({f"{a.var}_log": np.log(q + a.eps).astype("float32")}, index=df.index)
        sqrts[b] = pd.DataFrame({f"{a.var}_sqrt": np.sqrt(q).astype("float32")}, index=df.index)
        if i % 500 == 0:
            print(f"  {i}/{len(basins)}", flush=True)

    if missing:
        print(f"{len(missing)} basins could not be read, e.g. {missing[:3]}")
        bad = [b for b, _ in missing if b in train]
        if bad:
            sys.exit(f"ABORT: {len(bad)} TRAINING basins unreadable -- NH would fail on them: {bad[:5]}")
    if noq:
        print(f"{len(noq)} basins have no '{a.var}' column (written as NaN), e.g. {noq[:5]}")

    os.makedirs(a.out_dir, exist_ok=True)
    out = {}
    for name, d in (("log", logs), ("sqrt", sqrts)):
        p = os.path.abspath(os.path.join(a.out_dir, f"{a.var}_{name}_c3.p"))
        with open(p, "wb") as f:
            pickle.dump(d, f)
        out[name] = p
        print(f"wrote {p}  ({len(d)} basins, {os.path.getsize(p)/1e9:.2f} GB)")

    # round-trip check on a few basins with data
    chk = [b for b in logs if logs[b].iloc[:, 0].notna().any()][:5]
    for b in chk:
        df = nh_load(data_dir, b) if nh_load else load_fallback(data_dir, b)
        q = df[a.var].astype("float64").clip(lower=0).to_numpy()
        ql = np.exp(logs[b].iloc[:, 0].to_numpy(float)) - a.eps
        qs = np.clip(sqrts[b].iloc[:, 0].to_numpy(float), 0, None) ** 2
        ok = np.isfinite(q)
        rl = np.nanmax(np.abs(ql[ok] - q[ok]) / np.maximum(q[ok], a.eps))
        rs = np.nanmax(np.abs(qs[ok] - q[ok]) / np.maximum(q[ok], a.eps))
        print(f"round-trip {b}: max rel err log {rl:.1e}, sqrt {rs:.1e}")

    meta = dict(created=dt.datetime.now().isoformat(timespec="seconds"), source_config=a.config,
                data_dir=str(data_dir), lists=lists, eps_mm_per_day=a.eps, var=a.var,
                n_basins=len(logs), unreadable=[b for b, _ in missing], no_streamflow=noq,
                files=out, back_transform={"log": "exp(y) - eps, clipped at 0", "sqrt": "max(y, 0)**2"})
    mp = os.path.join(a.out_dir, "transformed_targets_c3.json")
    json.dump(meta, open(mp, "w"), indent=1)
    print(f"metadata -> {mp}")


if __name__ == "__main__":
    main()
