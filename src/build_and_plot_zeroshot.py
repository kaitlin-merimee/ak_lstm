#!/usr/bin/env python
"""
build_and_plot_zeroshot.py

Step 1: concatenate runs/*/alaska_eval_metrics.csv into one long table with a
  run column, and report which runs actually carry open-water metrics. This
  replaces the stale figures/tables/per_basin_long.csv, whose NSE_ow column
  was never populated.

Step 2: draw the zero-shot open-water CDF, curated by narrative role rather
  than by ranking.

Run with --inspect to do step 1 only and see what run names exist.
"""

import argparse, glob, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_TABLE = Path("figures/tables/per_basin_all_ow.csv")
OUT_FIG = Path("figures/act1")

EXCLUDE = {
    "akmaritime_15011880",
    "akmaritime_15015595",
    "akmaritime_15019990",
}

METRICS = [("NSE_ow", "Open-water NSE"), ("KGE_ow", "Open-water KGE")]
XLIM = (-1.0, 1.0)

# Prefix patterns -- run dirs carry timestamps, so these match on the stem.
# Each entry earns its place by carrying a step in the argument.
CURVES = [
    ("lookback_nse_v3_lb730",  "Zero-shot, 730 d lookback", dict(color="#1f77b4", lw=2.2)),
    ("strat_R_melt_",          "Melt-matched donors",       dict(color="#d62728", lw=1.8)),
    ("strat_R_rand_n1352_for_melt", "Size-matched control", dict(color="#d62728", lw=1.5, ls=":")),
    ("abl_statics_embed",      "Statics-embed backbone",    dict(color="#2ca02c", lw=1.6)),
]
# Backbone seed replicates, drawn as one envelope: Act 1 in a single object.
SEED_PATTERN = re.compile(r"bench.*h1024_wd1e5.*nse", re.I)


def load_all():
    paths = sorted(glob.glob("runs/*/alaska_eval_metrics.csv"))
    print(f"found {len(paths)} per-run metric files")
    frames, no_ow = [], []
    for p in paths:
        run = Path(p).parent.name
        try:
            d = pd.read_csv(p)
        except Exception as e:
            print(f"  READ FAIL {run}: {e}")
            continue
        if "NSE_ow" not in d.columns:
            no_ow.append(run)
            continue
        d["run"] = run
        d["_mtime"] = pd.Timestamp(Path(p).stat().st_mtime, unit="s")
        frames.append(d)
    if no_ow:
        print(f"  {len(no_ow)} runs lack NSE_ow (not re-derived); first few:")
        for r in no_ow[:5]:
            print(f"    {r}")
    df = pd.concat(frames, ignore_index=True, sort=False)
    print(f"  concatenated: {len(df)} rows, {df['run'].nunique()} runs, "
          f"{df['basin'].nunique()} basins")
    print(f"  eval file mtimes: {df['_mtime'].min()} .. {df['_mtime'].max()}")
    return df


def scored(df):
    return df[~df["basin"].astype(str).isin(EXCLUDE)]


def stem(run):
    """Strip the trailing _DDMM_HHMMSS timestamp."""
    return re.sub(r"_\d{4}_\d{6}$", "", run)


def report(df):
    d = scored(df)
    g = (d.dropna(subset=["NSE_ow"])
           .groupby("run")
           .agg(n_ow=("NSE_ow", "size"), NSE_ow_med=("NSE_ow", "median")))
    g = g[g["n_ow"] >= 40].sort_values("NSE_ow_med", ascending=False)
    print(f"\nruns with >=40 scored open-water gauges: {len(g)}")
    print(g.head(20).to_string())
    print("\nseed-pattern matches:")
    for r in sorted({r for r in d["run"].unique() if SEED_PATTERN.search(r)}):
        print(f"  {r}")


def ecdf(v):
    v = np.sort(np.asarray(v, float))
    v = v[~np.isnan(v)]
    return v, np.arange(1, len(v) + 1) / len(v)


def plot(df):
    d = scored(df)
    d["_stem"] = d["run"].map(stem)

    OUT_FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), constrained_layout=True)

    for ax, (metric, xlabel) in zip(axes, METRICS):
        print(f"  {metric}:")
        counts = {}

        # seed envelope
        seed_runs = sorted({r for r in d["run"].unique() if SEED_PATTERN.search(r)})
        seeds = []
        for r in seed_runs:
            v = d.loc[d["run"] == r, metric].dropna().values
            if len(v):
                seeds.append(v)
        if len(seeds) >= 2:
            grid = np.linspace(XLIM[0] - 3, XLIM[1] + 3, 500)
            curves = []
            for s in seeds:
                x, y = ecdf(s)
                curves.append(np.interp(grid, x, y, left=0.0, right=1.0))
            lo, hi = np.min(curves, 0), np.max(curves, 0)
            ax.fill_between(grid, lo, hi, color="#1f77b4", alpha=0.16, zorder=1,
                            label=f"Backbone seed range (n={len(seeds)} seeds)")
            counts["seed band"] = f"{len(seeds)} seeds x {len(seeds[0])}"
        else:
            print(f"    WARNING: only {len(seeds)} seed run(s) matched -- no band")

        for pat, label, style in CURVES:
            sub = d[d["_stem"].str.startswith(pat)]
            if sub.empty:
                print(f"    WARNING: no run matching '{pat}'")
                continue
            runs = sub["run"].unique()
            if len(runs) > 1:
                print(f"    NOTE: '{pat}' matched {len(runs)} runs, using {runs[0]}")
                sub = sub[sub["run"] == runs[0]]
            v = sub[metric].dropna().values
            if len(v) == 0:
                print(f"    WARNING: '{pat}' has no {metric} values")
                continue
            x, y = ecdf(v)
            ax.plot(x, y, label=f"{label} (n={len(x)})", zorder=4, **style)
            counts[label] = len(x)

        ax.axvline(0, color="0.6", lw=0.8, zorder=0)
        ax.set_xlim(*XLIM); ax.set_ylim(0, 1)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Cumulative fraction of gauges")
        ax.grid(alpha=0.25, lw=0.5)
        ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
        print(f"    n per curve: {counts}")

    p = OUT_FIG / "cdf_openwater_zeroshot.png"
    fig.savefig(p, dpi=200)
    print(f"wrote {p}")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    a = ap.parse_args()

    df = load_all()
    OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["_mtime"]).to_csv(OUT_TABLE, index=False)
    print(f"wrote {OUT_TABLE}")

    report(df)
    if not a.inspect:
        plot(df)
