#!/usr/bin/env python
"""
collect_finetune.py -- gather ft_* fold results into one per-basin table.

Each LOO fold's test_results.p holds a single basin, so the folds are
concatenated back into the same schema as figures/act1/act1_per_basin_metrics.csv.
That makes the fine-tuned results a drop-in for every figure already built:

    ft  = pd.read_csv('figures/act3/act3_per_basin_metrics.csv')
    zs  = pd.read_csv('figures/act1/act1_per_basin_metrics.csv')
    # paired: zero-shot on x, fine-tuned on y

Usage:
    python src/collect_finetune.py
    python src/collect_finetune.py --scheme loo --out figures/act3/loo_metrics.csv
"""
import argparse
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm")
NAME_RE = re.compile(r"^finetune_(?P<base>.+?)_(?P<scheme>loo|sp\d+)_(?P<fold>[^_]+)_\d{4}_\d{6}$")


def _clean(o, s):
    m = np.isfinite(o) & np.isfinite(s)
    return o[m], s[m]


def nse(o, s):
    o, s = _clean(o, s)
    if o.size < 2:
        return np.nan
    d = np.sum((o - o.mean()) ** 2)
    return np.nan if d == 0 else 1 - np.sum((s - o) ** 2) / d


def beta(o, s):
    o, s = _clean(o, s)
    return np.nan if o.size < 2 or o.mean() == 0 else s.mean() / o.mean()


def alpha(o, s):
    o, s = _clean(o, s)
    return np.nan if o.size < 2 or o.std() == 0 else s.std() / o.std()


def pearson_r(o, s):
    o, s = _clean(o, s)
    if o.size < 2 or o.std() == 0 or s.std() == 0:
        return np.nan
    return float(np.corrcoef(o, s)[0, 1])


def kge(o, s):
    r, a, b = pearson_r(o, s), alpha(o, s), beta(o, s)
    if not all(np.isfinite([r, a, b])):
        return np.nan
    return 1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2)


def doy_clim(dates, obs):
    s = pd.Series(obs, index=pd.DatetimeIndex(dates))
    return s.groupby(s.index.dayofyear).transform("mean").values


def normalise_id(x):
    s = str(x).strip().split("_")[-1]
    s = "".join(c for c in s if c.isdigit())
    return s.zfill(8) if s else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(REPO), type=Path)
    ap.add_argument("--glob", default="finetune_*")
    ap.add_argument("--scheme", default=None, help="loo / sp5")
    ap.add_argument("--regimes", default="data/qc/akmaritime_regime_labels.csv")
    ap.add_argument("--out", default="figures/act3/act3_per_basin_metrics.csv")
    a = ap.parse_args()

    repo = Path(a.repo)

    reg = {}
    rp = repo / a.regimes
    if rp.exists():
        rr = pd.read_csv(rp)
        idc = next(c for c in rr.columns if c.lower() in
                   ("basin", "basin_id", "gauge_id", "usgs_site_no", "site_no", "id"))
        rc = next(c for c in rr.columns if c.lower() in
                  ("regime", "regime_label", "class", "label"))
        reg = {normalise_id(k): str(v).lower().strip() for k, v in zip(rr[idc], rr[rc])}

    # newest epoch per run dir
    found = {}
    for p in sorted((repo / "runs").glob(f"{a.glob}/test/model_epoch*/test_results.p")):
        run = p.parents[2].name
        ep = int(re.search(r"model_epoch(\d+)", str(p)).group(1))
        if run not in found or ep > found[run][0]:
            found[run] = (ep, p)

    recs, skipped = [], []
    for run, (ep, p) in sorted(found.items()):
        m = NAME_RE.match(run)
        if not m:
            skipped.append(run)
            continue
        if a.scheme and m["scheme"] != a.scheme:
            continue
        with open(p, "rb") as fh:
            d = pickle.load(fh)
        for basin, v in d.items():
            ds = v["1D"]["xr"]
            obs = ds["streamflow_obs"].isel(time_step=-1).values.astype("float64")
            sim = ds["streamflow_sim"].isel(time_step=-1).values.astype("float64")
            clim = doy_clim(ds["date"].values, obs)
            recs.append({
                "run": run, "base": m["base"], "scheme": m["scheme"], "fold": m["fold"],
                "epoch": ep, "basin": basin,
                "regime": reg.get(normalise_id(basin), "unknown"),
                "n_obs": int(np.isfinite(obs).sum()),
                "NSE": nse(obs, sim), "KGE": kge(obs, sim),
                "beta": beta(obs, sim), "alpha": alpha(obs, sim), "r": pearson_r(obs, sim),
                "NSE_clim": nse(obs, clim),
                "q_obs_mean": np.nanmean(obs), "q_sim_mean": np.nanmean(sim),
            })

    if not recs:
        raise SystemExit(f"no {a.glob} results under {repo/'runs'}")

    ft = pd.DataFrame(recs)
    ft["dNSE"] = ft["NSE"] - ft["NSE_clim"]

    op = repo / a.out
    op.parent.mkdir(parents=True, exist_ok=True)
    ft.to_csv(op, index=False)

    print(f"{len(found)} run dirs -> {len(ft)} basin-rows -> {op}")
    if skipped:
        print(f"  {len(skipped)} unparsed dir names, e.g. {skipped[:3]}")
    print()
    print(ft.groupby(["scheme", "base"])
            .agg(folds=("fold", "nunique"), basins=("basin", "nunique"),
                 NSE_med=("NSE", "median"), beta_med=("beta", "median"))
            .round(3).to_string())

    # duplicate guard: a basin scored twice under one base+scheme means duplicate dirs
    dup = (ft.groupby(["scheme", "base", "basin"]).size()
             .loc[lambda s: s > 1])
    if len(dup):
        print(f"\n!! {len(dup)} basin(s) scored more than once -- duplicate run dirs, "
              f"dedupe before using:\n{dup.head().to_string()}")


if __name__ == "__main__":
    main()
