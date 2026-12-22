#!/usr/bin/env python
"""nh_to_common.py -- NeuralHydrology test pickles -> common results schema.

Implements Protocol v0.4 section 12:
  observations.parquet   gauge_id, date, obs          (one shared file)
  <run>.parquet          gauge_id, date, sim          (one per run)
  run_registry.csv       one row per run (dir, epoch, date coverage, flags)

Design notes
  * Reads runs/<run>/test/model_epoch0NN/test_results.p (highest epoch).
    Structure: d[basin]['1D']['xr'] -> Dataset(date, time_step) with
    streamflow_obs / streamflow_sim;  isel(time_step=-1) is the universal accessor.
  * gauge_id is the bare USGS number (prefix 'akmaritime_' stripped).
  * Every run is CLIPPED to the scoring window, but its native coverage and
    epoch are recorded and FLAGGED -- this is the check that would have caught
    the h256_wd1e4 run scored on 12,418 days, and the epoch-1 / epoch-14 seq2seq runs.
  * --merge NAME globs many single-fold runs (e.g. LOO fine-tunes) into ONE
    predictions file; duplicates of (gauge_id, date) are an error unless --allow-dupes.

Examples (run from the repo root, inside the conda env):
  python src/nh_to_common.py --glob 'bench_c3_*' --expect-epoch 20 --out results/common
  python src/nh_to_common.py --glob 'abl_c3_logq*' --transform log --out results/common
  python src/nh_to_common.py --glob 'finetune_c3_h1024_loo_*' --merge ft_t2_h1024_loo \\
         --expect-epoch 8 --out results/common
"""
import argparse
import glob
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd

WINDOW = ("2010-10-01", "2024-09-30")
PREFIX = re.compile(r"^[a-z_]*?(?=\d{6,})")  # akmaritime_15008000 -> 15008000


def write_table(df, path):
    try:
        df.to_parquet(path + ".parquet", index=False)
    except Exception:  # no pyarrow on this node
        df.to_csv(path + ".csv.gz", index=False)


def read_table(path_noext):
    for ext, fn in ((".parquet", pd.read_parquet), (".csv.gz", pd.read_csv), (".csv", pd.read_csv)):
        if os.path.exists(path_noext + ext):
            return fn(path_noext + ext)
    return None


def latest_pickle(run_dir):
    eps = glob.glob(os.path.join(run_dir, "test", "model_epoch*", "test_results.p"))
    if not eps:
        return None, None
    eps.sort(key=lambda p: int(re.search(r"model_epoch(\d+)", p).group(1)))
    p = eps[-1]
    return p, int(re.search(r"model_epoch(\d+)", p).group(1))


def back_transform(y, kind, eps):
    y = np.asarray(y, dtype=float)
    if kind == "log":
        return np.clip(np.exp(y) - eps, 0, None)
    if kind == "sqrt":
        return np.clip(y, 0, None) ** 2
    return y


def load_run(pkl, transform="none", eps=0.01):
    """Returns obs, sim in flow units. Target variable is detected from the *_sim key,
    so streamflow_log / streamflow_sqrt runs are read and back-transformed."""
    with open(pkl, "rb") as f:
        d = pickle.load(f)
    obs_rows, sim_rows, target = [], [], None
    for basin, v in d.items():
        ds = v["1D"]["xr"]
        if "time_step" in ds.dims:
            ds = ds.isel(time_step=-1)
        if target is None:
            sims = [k for k in ds.data_vars if k.endswith("_sim")]
            if len(sims) != 1:
                sys.exit(f"{pkl}: expected one *_sim variable, found {sims}")
            target = sims[0][:-4]
            if target != "streamflow" and transform == "none":
                sys.exit(f"{pkl}: target is '{target}' -- pass --transform log|sqrt (and --eps)")
        dates = pd.to_datetime(ds["date"].values)
        gid = PREFIX.sub("", basin)
        obs_rows.append(pd.DataFrame({"gauge_id": gid, "date": dates,
                                      "obs": back_transform(ds[target + "_obs"].values, transform, eps)}))
        sim_rows.append(pd.DataFrame({"gauge_id": gid, "date": dates,
                                      "sim": back_transform(ds[target + "_sim"].values, transform, eps)}))
    return pd.concat(obs_rows, ignore_index=True), pd.concat(sim_rows, ignore_index=True)


def clip(df):
    return df[(df["date"] >= WINDOW[0]) & (df["date"] <= WINDOW[1])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--glob", required=True, help="pattern RELATIVE to runs/ (not runs/...)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-epoch", type=int, default=20, help="flag runs whose last epoch differs")
    ap.add_argument("--merge", default=None, help="concatenate every matched run into one predictions file")
    ap.add_argument("--allow-dupes", action="store_true")
    ap.add_argument("--obs-tol", type=float, default=1e-6, help="max obs disagreement vs shared file")
    ap.add_argument("--transform", choices=["none", "log", "sqrt"], default="none",
                    help="back-transform a streamflow_log / streamflow_sqrt target before scoring")
    ap.add_argument("--eps", type=float, default=None, help="log offset; default read from --meta")
    ap.add_argument("--meta", default="data/transformed_targets/transformed_targets_c3.json")
    a = ap.parse_args()

    if a.transform == "log" and a.eps is None:
        import json
        a.eps = json.load(open(a.meta))["eps_mm_per_day"]
    os.makedirs(a.out, exist_ok=True)
    dirs = sorted(d for d in glob.glob(os.path.join(a.runs_dir, a.glob)) if os.path.isdir(d))
    if not dirs:
        sys.exit(f"no run dirs match {a.runs_dir}/{a.glob} (pattern is relative to {a.runs_dir}/)")

    shared = read_table(os.path.join(a.out, "observations"))
    registry, merged = [], []
    w0, w1 = pd.Timestamp(WINDOW[0]), pd.Timestamp(WINDOW[1])
    n_window = (w1 - w0).days + 1

    for d in dirs:
        name = os.path.basename(d)
        pkl, ep = latest_pickle(d)
        if pkl is None:
            registry.append(dict(run=name, status="NO_PICKLE"))
            print(f"[skip] {name}: no test_results.p")
            continue
        obs, sim = load_run(pkl, a.transform, a.eps if a.eps is not None else 0.01)
        native = sim.groupby("gauge_id")["date"].agg(["min", "max", "count"])
        covers = bool(((native["min"] <= w0) & (native["max"] >= w1)).all())
        flags = []
        if ep != a.expect_epoch:
            flags.append(f"EPOCH_{ep}_not_{a.expect_epoch}")
        if int(native["count"].max()) > n_window:
            flags.append(f"NATIVE_WINDOW_LONGER_max{int(native['count'].max())}d")
        if not covers:
            flags.append("DOES_NOT_COVER_WINDOW")
        obs, sim = clip(obs), clip(sim)

        # shared observations: first writer wins, every later run must agree
        ob = obs.dropna(subset=["obs"])
        if shared is None and a.transform != "none":
            sys.exit("score an untransformed run first so observations come from the raw target")
        if shared is None:
            shared = ob.copy()
            shared["date"] = pd.to_datetime(shared["date"])
        else:
            m = ob.merge(shared, on=["gauge_id", "date"], suffixes=("", "_ref"))
            tol = a.obs_tol if a.transform == "none" else 1e-4 * np.maximum(np.abs(m["obs_ref"]), 1.0)
            bad = int((np.abs(m["obs"] - m["obs_ref"]) > tol).sum())
            new = ob.merge(shared[["gauge_id", "date"]], on=["gauge_id", "date"], how="left", indicator=True)
            new = new[new["_merge"] == "left_only"][["gauge_id", "date", "obs"]]
            if bad:
                flags.append(f"OBS_DISAGREES_{bad}")
            if len(new) and a.transform == "none":
                shared = pd.concat([shared, new], ignore_index=True)

        registry.append(dict(run=name, pickle=pkl, epoch=ep, transform=a.transform, n_gauges=sim["gauge_id"].nunique(),
                             native_min=native["min"].min(), native_max=native["max"].max(),
                             flags=";".join(flags) or "ok", status="read"))
        print(f"[{'FLAG' if flags else ' ok '}] {name} ep{ep} gauges={sim['gauge_id'].nunique()} {';'.join(flags)}")
        if a.merge:
            merged.append(sim)
        else:
            write_table(sim, os.path.join(a.out, name))

    if a.merge and merged:
        m = pd.concat(merged, ignore_index=True)
        dup = int(m.duplicated(["gauge_id", "date"]).sum())
        if dup and not a.allow_dupes:
            sys.exit(f"{dup} duplicated (gauge_id, date) rows across merged runs -- "
                     "folds overlap; check test lists or pass --allow-dupes (keeps last)")
        m = m.drop_duplicates(["gauge_id", "date"], keep="last")
        write_table(m, os.path.join(a.out, a.merge))
        print(f"merged {len(merged)} runs -> {a.merge}: {m['gauge_id'].nunique()} gauges")

    write_table(shared.sort_values(["gauge_id", "date"]), os.path.join(a.out, "observations"))
    reg_path = os.path.join(a.out, "run_registry.csv")
    new_reg = pd.DataFrame(registry)
    if os.path.exists(reg_path):
        old = pd.read_csv(reg_path)
        new_reg = pd.concat([old[~old["run"].isin(new_reg["run"])], new_reg], ignore_index=True)
    new_reg.to_csv(reg_path, index=False)
    print(f"registry -> {reg_path}")


if __name__ == "__main__":
    main()
