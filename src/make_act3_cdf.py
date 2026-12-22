#!/usr/bin/env python
"""
make_act3_cdf.py — open-water NSE and KGE CDFs for the local-data family.

Uses only the Sep 4 tables, which are the ones with open-water columns:
  finetune_per_basin.csv        (base, proto) x fold target
  joint_heldout_per_basin.csv   one row per basin, pooled over folds
  finetune_sweep_per_basin.csv  the four lr/epoch/freeze arms, 11 basins

Zero-shot is deliberately absent: per_basin_long.csv carries no open-water
metrics, so any zero-shot curve here would be fabricated.

Figure 1 — Act 3: how much does local data buy, and does donor choice still
matter once it is available.
Figure 2 — the fine-tuning configuration result. sweepb's curve not crossing
zero is the whole argument for the lr retune.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T = Path("figures/tables")
OUT = Path("figures/act3")

# v12 s2.1 -- the exclusions live in metrics_table, not in these CSVs, so they
# must be applied here too or the denominator silently differs from the paper.
EXCLUDE = {
    "akmaritime_15011880",
    "akmaritime_15015595",
    "akmaritime_15019990",
}

METRICS = [("NSE_ow", "Open-water NSE"), ("KGE_ow", "Open-water KGE")]
XLIM = (-1.0, 1.0)

# Act 3 curves: backbone, the donor-curated arm, the winner, and the joint
# pooled held-out number for context.
ACT3 = [
    ("nse_v3",        "loo", "Fine-tuned (LOO), backbone",      dict(color="#7f7f7f", lw=1.8)),
    ("R_melt",        "loo", "Fine-tuned (LOO), melt donors",   dict(color="#d62728", lw=1.8)),
    ("statics_embed", "loo", "Fine-tuned (LOO), statics-embed", dict(color="#2ca02c", lw=2.2)),
]
JOINT_LABEL = "Joint training, held-out pooled"


def ecdf(v):
    v = np.sort(np.asarray(v, float))
    v = v[~np.isnan(v)]
    return v, np.arange(1, len(v) + 1) / len(v)


def scored(df):
    b = df["basin"].astype(str)
    return df[~b.isin(EXCLUDE)]


def plot_curve(ax, vals, label, style, counts):
    vals = np.asarray(vals, float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        print(f"    WARNING: no data for '{label}'")
        return
    x, y = ecdf(vals)
    ax.plot(x, y, label=f"{label} (n={len(x)})", **style)
    counts[label] = len(x)


def finish(ax, xlabel):
    ax.axvline(0, color="0.6", lw=0.8, zorder=0)
    ax.set_xlim(*XLIM)
    ax.set_ylim(0, 1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Cumulative fraction of gauges")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)


def figure_act3():
    ft = scored(pd.read_csv(T / "finetune_per_basin.csv"))
    jt = scored(pd.read_csv(T / "joint_heldout_per_basin.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), constrained_layout=True)
    for ax, (metric, xlabel) in zip(axes, METRICS):
        if metric not in ft.columns:
            sys.exit(f"{metric} missing from finetune_per_basin.csv")
        print(f"  {metric}:")
        counts = {}
        for base, proto, label, style in ACT3:
            sub = ft[(ft["base"] == base) & (ft["proto"] == proto)]
            plot_curve(ax, sub[metric].values, label, style, counts)
        if metric in jt.columns:
            plot_curve(ax, jt[metric].values, JOINT_LABEL,
                       dict(color="#9467bd", lw=1.8, ls="--"), counts)
        else:
            print(f"    WARNING: {metric} not in joint table")
        finish(ax, xlabel)
        print(f"    n per curve: {counts}")

    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "cdf_openwater_act3.png"
    fig.savefig(p, dpi=200)
    print(f"wrote {p}")
    plt.close(fig)


def figure_sweep():
    sw = pd.read_csv(T / "finetune_sweep_per_basin.csv")
    # The arm column name is not known ahead of time -- find the column with
    # exactly 4 distinct values across 44 rows.
    arm_col = None
    for c in sw.columns:
        if c == "basin":
            continue
        if sw[c].dtype == object and sw[c].nunique() == 4:
            arm_col = c
            break
    if arm_col is None:
        print("  could not identify the arm column; columns are:")
        print(f"    {sw.columns.tolist()}")
        print(sw.head(3).to_string())
        return
    print(f"  arm column: {arm_col} -> {sorted(sw[arm_col].unique())}")

    sw = scored(sw)
    palette = ["#1f77b4", "#2ca02c", "#d62728", "#ff7f0e"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), constrained_layout=True)
    for ax, (metric, xlabel) in zip(axes, METRICS):
        if metric not in sw.columns:
            print(f"    WARNING: {metric} not in sweep table")
            continue
        counts = {}
        for i, arm in enumerate(sorted(sw[arm_col].unique())):
            sub = sw[sw[arm_col] == arm]
            plot_curve(ax, sub[metric].values, str(arm),
                       dict(color=palette[i % 4], lw=1.8), counts)
        finish(ax, xlabel)
        print(f"    n per arm ({metric}): {counts}")

    p = OUT / "cdf_openwater_ft_sweep.png"
    fig.savefig(p, dpi=200)
    print(f"wrote {p}")
    plt.close(fig)


if __name__ == "__main__":
    print("Figure 1 (Act 3):")
    figure_act3()
    print("Figure 2 (fine-tune sweep):")
    figure_sweep()
