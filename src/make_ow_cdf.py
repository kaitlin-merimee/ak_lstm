#!/usr/bin/env python
"""
make_ow_cdf.py — open-water NSE and KGE CDFs, curated by narrative role.

Run `python make_ow_cdf.py --inspect` first: it locates the per-basin tables,
prints their columns and the run names they contain, and writes nothing. Use
that output to fill in RUNS below, then run without --inspect.

Selection principle: each curve earns its place by carrying a step in the
argument, not by ranking well. Climatology is the anchor and appears in both
panels. The four backbone seeds are drawn as one shaded band, not four lines,
because "the architecture grid sits inside seed noise" is a single claim.
"""

import argparse, glob, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TABLE_DIR = Path("figures/tables")
OUT = Path("figures/act_overview")

# Edit after --inspect. Key = exact run name in the table; value = (label, style).
# Panel A: zero-shot family. Panel B: local-data family.
RUNS_A = {
    "lookback_lb730":            ("Zero-shot, 730 d lookback",      dict(color="#1f77b4", lw=2)),
    "strat_R_melt":              ("Melt-matched donors",            dict(color="#d62728", lw=2)),
    "ctrl_R_melt_sizematched":   ("Size-matched control",           dict(color="#d62728", lw=1.5, ls=":")),
}
RUNS_B = {
    "finetune_statics_embed_loo":     ("Fine-tuned (LOO), lr 1e-5",  dict(color="#2ca02c", lw=2)),
    "finetune_statics_embed_loo_lr2e6": ("Fine-tuned (LOO), lr 2e-6", dict(color="#2ca02c", lw=2, ls="--")),
    "joint_heldout_pooled":           ("Joint, held-out pooled",     dict(color="#9467bd", lw=2)),
    "temporal_R_melt":                ("Temporal ceiling*",          dict(color="#7f7f7f", lw=1.8, ls="-.")),
}
# The four backbone seeds, drawn as an envelope.
SEED_RUNS = [
    "bench_h1024_wd1e5_nse_v3",
    "bench_nse_h1024_wd1e5_s43",
    "bench_nse_h1024_wd1e5_s44",
    "bench_nse_h1024_wd1e5_s45",
]
CLIM_RUN = "climatology_doy"   # not built yet -- script warns and continues

METRICS = [("NSE_ow", "Open-water NSE"), ("KGE_ow", "Open-water KGE")]
XLIM = (-1.0, 1.0)


def find_tables():
    cands = sorted(glob.glob(str(TABLE_DIR / "*per_basin*.csv")))
    if not cands:
        sys.exit(f"no per-basin tables under {TABLE_DIR}")
    return [Path(c) for c in cands]


def load(paths):
    frames = []
    for p in paths:
        if p.name.endswith("_91.csv"):
            print(f"  skipping {p.name} (old 91-gauge denominator)")
            continue
        df = pd.read_csv(p)
        df["_src"] = p.name
        frames.append(df)
    if not frames:
        sys.exit("all candidate tables were the old denominator -- regenerate first")
    return pd.concat(frames, ignore_index=True, sort=False)


def guess_col(df, options):
    for o in options:
        if o in df.columns:
            return o
    low = {c.lower(): c for c in df.columns}
    for o in options:
        if o.lower() in low:
            return low[o.lower()]
    return None


def inspect(df):
    print("\ncolumns:")
    for c in df.columns:
        print(f"  {c}")
    rc = guess_col(df, ["run", "run_name", "experiment_name", "model"])
    print(f"\nrun column guess: {rc}")
    if rc:
        names = sorted(df[rc].astype(str).unique())
        print(f"{len(names)} distinct runs:")
        for n in names:
            print(f"  {n}")
    bc = guess_col(df, ["basin", "basin_id", "gauge", "gauge_id"])
    print(f"\nbasin column guess: {bc}")
    if bc:
        print(f"  {df[bc].nunique()} distinct basins")
    for m, _ in METRICS:
        print(f"metric {m}: {'present' if m in df.columns else 'ABSENT'}")


def ecdf(vals):
    v = np.sort(np.asarray(vals, dtype=float))
    v = v[~np.isnan(v)]
    return v, np.arange(1, len(v) + 1) / len(v)


def series_for(df, rc, run, metric):
    sub = df[df[rc].astype(str) == run]
    if sub.empty:
        sub = df[df[rc].astype(str).str.startswith(run)]
    if sub.empty or metric not in sub.columns:
        return None
    return sub[metric].dropna().values


def draw_panel(ax, df, rc, spec, metric, label):
    n_used = {}

    clim = series_for(df, rc, CLIM_RUN, metric)
    if clim is None:
        print(f"  WARNING: climatology baseline '{CLIM_RUN}' not found -- "
              "panel has no reference curve")
    else:
        x, y = ecdf(clim)
        ax.plot(x, y, color="k", lw=1.6, ls="--", label="Day-of-year climatology", zorder=5)
        n_used["climatology"] = len(x)

    seeds = [series_for(df, rc, r, metric) for r in SEED_RUNS]
    seeds = [s for s in seeds if s is not None and len(s)]
    if len(seeds) >= 2:
        grid = np.linspace(XLIM[0] - 2, XLIM[1] + 2, 400)
        curves = []
        for s in seeds:
            x, y = ecdf(s)
            curves.append(np.interp(grid, x, y, left=0.0, right=1.0))
        lo, hi = np.min(curves, axis=0), np.max(curves, axis=0)
        ax.fill_betweenx(np.linspace(0, 1, 1), 0, 0)  # no-op keeps legend order stable
        ax.fill_between(grid, lo, hi, color="#1f77b4", alpha=0.18,
                        label=f"Backbone seed range (n={len(seeds)})", zorder=1)
        n_used["seed band"] = len(seeds)

    for run, (lbl, style) in spec.items():
        vals = series_for(df, rc, run, metric)
        if vals is None or len(vals) == 0:
            print(f"  WARNING: no rows for '{run}' -- omitted")
            continue
        x, y = ecdf(vals)
        ax.plot(x, y, label=lbl, zorder=4, **style)
        n_used[run] = len(x)

    ax.axvline(0, color="0.6", lw=0.8, zorder=0)
    ax.set_xlim(*XLIM)
    ax.set_ylim(0, 1)
    ax.set_xlabel(label)
    ax.set_ylabel("Cumulative fraction of gauges")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
    print(f"  gauge counts: {n_used}")
    return n_used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args()

    paths = find_tables()
    print("candidate tables:")
    for p in paths:
        print(f"  {p}")
    df = load(paths)

    if args.inspect:
        inspect(df)
        return

    rc = guess_col(df, ["run", "run_name", "experiment_name", "model"])
    if rc is None:
        sys.exit("could not identify a run-name column -- run --inspect")

    OUT.mkdir(parents=True, exist_ok=True)
    for panel_name, spec in [("A_zeroshot", RUNS_A), ("B_localdata", RUNS_B)]:
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), constrained_layout=True)
        for ax, (metric, label) in zip(axes, METRICS):
            if metric not in df.columns:
                sys.exit(f"{metric} not in tables -- open-water metrics not regenerated yet")
            print(f"{panel_name} / {metric}:")
            draw_panel(ax, df, rc, spec, metric, label)
        out = OUT / f"cdf_openwater_{panel_name}.png"
        fig.savefig(out, dpi=200)
        print(f"wrote {out}")
        plt.close(fig)


if __name__ == "__main__":
    main()
