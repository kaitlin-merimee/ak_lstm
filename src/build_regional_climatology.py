#!/usr/bin/env python3
"""
build_regional_climatology.py -- regionalised climatology baselines for ak_lstm.

The at-site day-of-year climatology used so far is not available at a truly
ungauged site. This builds two baselines that ARE, and scores both at the
maritime AK evaluation gauges so model skill can be quoted against a fair
reference.

  R1 (primary)  donor-transfer: mean DOY climatology of the k donors nearest
                the target in <space>, in mm/day.
  R2 (variant)  regime-pool: mean DOY climatology of all donors in the
                target's PREDICTED regime class (forcing_only classifier).

Caravan streamflow is already area-normalised (mm/day), so no drainage-area
scaling is applied -- donor and target series are directly comparable. Say so
in the methods; it is the step a reviewer will look for.

Climatologies are built over the DONOR TRAINING period and scored over the
model TEST period, so there is no temporal leakage into the evaluation.

Usage:
    python build_regional_climatology.py --inspect
    python build_regional_climatology.py --k 20 --space forcing
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXCLUDE_BASINS = {"15011880", "15015595", "15019990"}
OPEN_WATER_MONTHS = [4, 5, 6, 7, 8, 9, 10]          # Nov-Mar excluded
CARAVAN = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/"
               "CARAVAN/caravan_unified")


# --------------------------------------------------------------------------
# io
# --------------------------------------------------------------------------

def read_basin_list(path: Path) -> list[str]:
    ids = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    return [b for b in ids if b.split("_")[-1] not in EXCLUDE_BASINS]


def timeseries_path(basin: str) -> Path:
    """NH resolves subdataset as basin.split('_')[0] -- match that exactly."""
    sub = basin.split("_")[0]
    return CARAVAN / "timeseries" / "csv" / sub / f"{basin}.csv"


def load_flow(basin: str, q_col: str, date_col: str) -> pd.Series | None:
    p = timeseries_path(basin)
    if not p.is_file():
        return None
    try:
        df = pd.read_csv(p, usecols=[date_col, q_col])
    except Exception:
        return None
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    s = (df.dropna(subset=[date_col])
           .set_index(date_col)[q_col]
           .astype(float)
           .sort_index())
    return s if len(s) else None


# --------------------------------------------------------------------------
# climatology
# --------------------------------------------------------------------------

def doy_climatology(s: pd.Series, start: str, end: str,
                    min_years: int = 5) -> pd.Series | None:
    """Mean flow by day-of-year (1-366) over [start, end]. Smoothed +-2 days."""
    w = s.loc[start:end].dropna()
    if w.empty:
        return None
    doy = w.index.dayofyear
    clim = w.groupby(doy).mean()
    counts = w.groupby(doy).size()
    if counts.median() < min_years:
        return None
    clim = clim.reindex(range(1, 367)).interpolate(limit_direction="both")
    # wrap-around smoothing so 31 Dec / 1 Jan are continuous
    tripled = pd.concat([clim, clim, clim], ignore_index=True)
    sm = tripled.rolling(5, center=True, min_periods=1).mean()
    return pd.Series(sm.iloc[366:732].values, index=range(1, 367))


def nse(obs: np.ndarray, sim: np.ndarray) -> float:
    if len(obs) < 2:
        return np.nan
    denom = ((obs - obs.mean()) ** 2).sum()
    if denom <= 0:
        return np.nan
    return float(1 - ((obs - sim) ** 2).sum() / denom)


def score(obs: pd.Series, clim: pd.Series) -> dict:
    """NSE of a DOY climatology against observations, both windows."""
    df = pd.DataFrame({"obs": obs})
    df["sim"] = clim.reindex(df.index.dayofyear).values
    df = df.dropna()
    out = {"n": len(df), "NSE": nse(df["obs"].values, df["sim"].values)}

    ow = df[df.index.month.isin(OPEN_WATER_MONTHS)]
    out["n_ow"] = len(ow)
    out["NSE_ow"] = nse(ow["obs"].values, ow["sim"].values) if len(ow) else np.nan
    return out


# --------------------------------------------------------------------------
# donor selection
# --------------------------------------------------------------------------

def load_feature_space(space: str, feats_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(feats_path)
    if df.index.name is None and "basin" in df.columns:
        df = df.set_index("basin")
    if space == "forcing":
        cols = [c for c in df.columns if c.endswith("_f")]
        if not cols:
            cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            print(f"  no *_f columns; using all {len(cols)} numeric columns")
    else:
        cols = [c for c in df.columns
                if pd.api.types.is_numeric_dtype(df[c]) and not c.endswith("_f")]
    return df[cols].astype(float)


def nearest_donors(target: str, donors: list[str], feats: pd.DataFrame,
                   k: int) -> list[str]:
    """k nearest donors by z-scored Euclidean distance. Donor stats set scale."""
    pool = [d for d in donors if d in feats.index]
    if target not in feats.index or not pool:
        return []
    sub = feats.loc[pool].dropna(axis=1, how="any")
    if sub.empty or sub.shape[1] == 0:
        return []
    mu, sd = sub.mean(), sub.std().replace(0, np.nan)
    z = (sub - mu) / sd
    tz = (feats.loc[target, sub.columns] - mu) / sd
    if tz.isna().any():
        z = z.loc[:, ~tz.isna()]
        tz = tz.dropna()
    if z.shape[1] == 0:
        return []
    d = np.sqrt(((z - tz) ** 2).sum(axis=1))
    return d.nsmallest(k).index.tolist()


def pool_climatology(basins: list[str], clim_cache: dict) -> pd.Series | None:
    """Mean DOY climatology across a set of donors, in mm/day."""
    series = [clim_cache[b] for b in basins if clim_cache.get(b) is not None]
    if not series:
        return None
    return pd.concat(series, axis=1).mean(axis=1)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--targets", default="data/basin_lists/maritime_eval_v2.txt")
    ap.add_argument("--donors", default="data/basin_lists/donors_train.txt")
    ap.add_argument("--feats", default="data/qc/forcing_feats.parquet")
    ap.add_argument("--regime-pred",
                    default="figures/tables/regime_classifier/ak_predictions.csv",
                    help="forcing_only AK regime predictions, for the R2 variant")
    ap.add_argument("--regime-dir", default="data/basin_lists/donor_strategies",
                    help="R_melt.txt / R_snow.txt / R_rain.txt live here")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--space", default="forcing", choices=["forcing", "statics"])
    ap.add_argument("--q-col", default="streamflow")
    ap.add_argument("--date-col", default="date")
    ap.add_argument("--clim-start", default="1981-10-01")
    ap.add_argument("--clim-end", default="2010-09-30")
    ap.add_argument("--test-start", default="2010-10-01")
    ap.add_argument("--test-end", default="2020-09-30")
    ap.add_argument("--min-n-ow", type=int, default=365)
    ap.add_argument("--inspect", action="store_true",
                    help="check paths and column names, write nothing")
    ap.add_argument("--out", default="figures/tables/regional_climatology.csv")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    targets = read_basin_list(repo / args.targets)
    donors = read_basin_list(repo / args.donors)
    print(f"targets: {len(targets)}   donors: {len(donors)}")

    if args.inspect:
        probe = targets[0]
        p = timeseries_path(probe)
        print(f"\nprobe target : {probe}")
        print(f"path         : {p}")
        print(f"exists       : {p.is_file()}")
        if p.is_file():
            head = pd.read_csv(p, nrows=3)
            print(f"columns      : {list(head.columns)}")
            print(head.to_string())
            for c in (args.date_col, args.q_col):
                print(f"  {'OK ' if c in head.columns else 'MISSING'} {c}")
        f = repo / args.feats
        print(f"\nfeats        : {f}  exists={f.is_file()}")
        r = repo / args.regime_pred
        print(f"regime preds : {r}  exists={r.is_file()}")
        print("\n--inspect set, nothing written")
        return

    feats = load_feature_space(args.space, repo / args.feats)
    print(f"feature space: {args.space}  ({feats.shape[1]} cols)")

    # --- donor climatologies, built once ---------------------------------
    print("building donor climatologies ...")
    clim_cache: dict[str, pd.Series | None] = {}
    for i, b in enumerate(donors, 1):
        s = load_flow(b, args.q_col, args.date_col)
        clim_cache[b] = doy_climatology(s, args.clim_start, args.clim_end) if s is not None else None
        if i % 1000 == 0:
            print(f"  {i}/{len(donors)}")
    usable = sum(v is not None for v in clim_cache.values())
    print(f"donors with usable climatology: {usable}/{len(donors)}")

    # --- regime pools for the R2 variant ---------------------------------
    regime_pools: dict[str, list[str]] = {}
    for label in ("R_melt", "R_snow", "R_rain"):
        f = repo / args.regime_dir / f"{label}.txt"
        if f.is_file():
            regime_pools[label.replace("R_", "")] = read_basin_list(f)
    pred = None
    pp = repo / args.regime_pred
    if pp.is_file():
        pdf = pd.read_csv(pp)
        bc = next((c for c in pdf.columns if c.lower() in
                   {"basin", "basin_id", "gauge_id"}), pdf.columns[0])
        rc = next((c for c in pdf.columns if c.lower() in ("forcing_only","predicted","pred_regime")), None) or next((c for c in pdf.columns if "pred" in c.lower()), None)
        if rc:
            pred = pdf.set_index(pdf[bc].astype(str).str.strip())[rc].astype(str)
    else:
        print(f"  note: {pp} not found -- R2 skipped")

    # --- score each target ------------------------------------------------
    rows = []
    for t in targets:
        obs = load_flow(t, args.q_col, args.date_col)
        if obs is None:
            rows.append({"basin": t, "status": "no timeseries"})
            continue
        obs = obs.loc[args.test_start:args.test_end].dropna()
        if obs.empty:
            rows.append({"basin": t, "status": "no test-period obs"})
            continue

        row = {"basin": t, "status": "ok"}

        # at-site reference, built on the same climatology period
        at_site = doy_climatology(obs if False else load_flow(t, args.q_col, args.date_col),
                                  args.clim_start, args.clim_end)
        if at_site is not None:
            for k_, v in score(obs, at_site).items():
                row[f"atsite_{k_}"] = v

        # R1 donor transfer
        sel = nearest_donors(t, donors, feats, args.k)
        row["R1_n_donors"] = len(sel)
        c1 = pool_climatology(sel, clim_cache)
        if c1 is not None:
            for k_, v in score(obs, c1).items():
                row[f"R1_{k_}"] = v

        # R2 regime pool
        if pred is not None and t in pred.index:
            lab = pred.loc[t]
            row["R2_regime"] = lab
            members = regime_pools.get(lab, [])
            row["R2_n_donors"] = len(members)
            c2 = pool_climatology(members, clim_cache)
            if c2 is not None:
                for k_, v in score(obs, c2).items():
                    row[f"R2_{k_}"] = v

        rows.append(row)

    out = pd.DataFrame(rows)
    if "R1_n_ow" in out.columns:
        out.loc[out["R1_n_ow"] < args.min_n_ow,
                [c for c in out.columns if c.endswith("_ow")]] = np.nan

    outpath = repo / args.out
    outpath.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(outpath, index=False)

    print(f"\nwrote {outpath}  ({len(out)} rows)")
    print("\nmedian NSE_ow across targets")
    for tag in ("atsite", "R1", "R2"):
        col = f"{tag}_NSE_ow"
        if col in out.columns:
            s = pd.to_numeric(out[col], errors="coerce").dropna()
            if len(s):
                print(f"  {tag:7s} n={len(s):3d}  median={s.median():+.3f}")


if __name__ == "__main__":
    main()
