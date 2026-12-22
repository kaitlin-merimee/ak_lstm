#!/usr/bin/env python
"""What moves ungauged skill: donor pool vs architecture/inputs, on identical gauges.

Median open-water NSE (bootstrap 95% CI over gauges) for every scored run, grouped by what was varied:
  (a) zero-shot, donor pool varied (one architecture)  - designed pool = filled, its size-matched random
      control = hollow, on the same row; dashed line = all donors (S0)
  (b) zero-shot, architecture / inputs varied (same 8,823 donors)
  (c) fine-tuned head+LSTM leave-one-out, architecture / inputs varied
  (d) target gauge included (ceiling), architecture / inputs varied
All medians use the gauges common to every plotted run (runs with < --min-gauges are dropped with a note).
Reads per_gauge.csv only; rerun after any scoring job.   python src/fig_levers.py [--tier fcast_s42]
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import figlib as fl

STAMP = r"_\d{4}_\d{6}$"


def classify(run, tier):
    """-> (group, label, role, n_donors) or None."""
    m = re.match(rf"donorv4_{tier}_(.+?)(?:{STAMP[:-1]})?$", run)
    if m:
        arm = m.group(1)
        c = re.match(r"X_rand_n(\d+)_for_(.+)", arm)
        if c:
            return "donor", c.group(2), "control", int(c.group(1))
        return "donor", arm, "pool", None
    if run.startswith("donorv4_"):
        return None  # other tiers / seeds
    m = re.match(r"ft_t2_(.+)_loo$", run)
    if m:
        return "ft", m.group(1), "pool", None
    m = re.match(r"ceiling_(.+?)_t2_lstm", run)
    if m:
        return "ceiling", fl.pretty(m.group(1)), "pool", None
    if re.match(r"(ft_|bench_fourier|joint|ceiling)", run):
        return None
    return "zs", fl.pretty(run), "pool", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="fcast_s42")
    ap.add_argument("--season", default="ow")
    ap.add_argument("--min-gauges", type=int, default=30)
    ap.add_argument("--xmin", type=float, default=-0.1, help="left axis limit; lower values are drawn at the edge")
    ap.add_argument("--out", default=fl.OUT_DIR)
    ap.add_argument("--keep-managed", action="store_true")
    a = ap.parse_args()

    pg = fl.load_per_gauge(a.season, keep_managed=a.keep_managed)
    meta = {}
    for run, n in pg.groupby("run")["g"].nunique().items():
        c = classify(run, a.tier)
        if c is None:
            continue
        if n < a.min_gauges:
            fl.log(f"  DROP  {run}: only {n} gauges (< {a.min_gauges})")
            continue
        meta[run] = c
    if not meta:
        raise SystemExit("no runs classified")
    common = set.intersection(*[set(pg[pg.run == r]["g"]) for r in meta])
    fl.log(f"{len(meta)} runs on {len(common)} common gauges")
    if len(common) < 20:
        raise SystemExit("fewer than 20 common gauges - a partial run is in the set; raise --min-gauges")

    rows = []
    for run, (grp, label, role, nd) in meta.items():
        x = pg[(pg.run == run) & pg.g.isin(common)]["nse"].to_numpy()
        lo, hi = fl.boot_median(x)
        rows.append({"group": grp, "label": label, "role": role, "n_donors": nd, "run": run,
                     "n_gauges": len(x), "nse_median": float(np.median(x)), "ci_lo": lo, "ci_hi": hi})
    t = pd.DataFrame(rows)
    # donor counts: a pool's size = its control's n; S0 = all donors
    size = t[t.role == "control"].set_index("label")["n_donors"].to_dict()

    panels = [("donor", "(a) Zero-shot: donor pool varied, one architecture"),
              ("zs", "(b) Zero-shot: architecture / inputs varied, all donors"),
              ("ft", "(c) Fine-tuned on other Alaska gauges (leave-one-out): architecture / inputs varied"),
              ("ceiling", "(d) Target gauge's own record included: architecture / inputs varied")]
    panels = [(g, ttl) for g, ttl in panels if (t.group == g).any()]
    order = {g: t[(t.group == g) & (t.role == "pool")].sort_values("nse_median")["label"].tolist() for g, _ in panels}
    heights = [max(len(order[g]), 2) + 1.6 for g, _ in panels]
    fl.style(plt)
    fig, axes = plt.subplots(len(panels), 1, figsize=(9.5, 0.33 * sum(heights) + 1.2), sharex=True,
                             gridspec_kw={"height_ratios": heights}, squeeze=False)
    xmax = min(1.0, float(t.ci_hi.max()) + 0.05)
    blue = fl.SERIES[0]
    for ax, (g, ttl) in zip(axes[:, 0], panels):
        sub, labs = t[t.group == g], order[g]
        pools = sub[sub.role == "pool"].set_index("label")
        spread = pools.nse_median.max() - pools.nse_median.min()
        ax.set_title(f"{ttl}\n", fontsize=10)
        ax.text(0, 1.02, f"range of medians {pools.nse_median.min():.2f} to {pools.nse_median.max():.2f} "
                         f"(spread {spread:.2f}, {len(pools)} runs)", transform=ax.transAxes, fontsize=8.5,
                color=fl.INK2, va="bottom")
        for y, lab in enumerate(labs):
            r = pools.loc[lab]
            ctl = sub[(sub.role == "control") & (sub.label == lab)]
            if len(ctl):
                c = ctl.iloc[0]
                ax.plot([max(c.nse_median, a.xmin), max(r.nse_median, a.xmin)], [y, y], color=fl.GRID, lw=2, zorder=1)
                ax.plot(max(c.nse_median, a.xmin), y, "o", ms=8, mfc=fl.SURFACE, mec=fl.INK2, mew=1.5, zorder=3)
            ax.plot([max(r.ci_lo, a.xmin), min(r.ci_hi, xmax)], [y, y], color=blue, lw=1.4, alpha=0.45, zorder=2)
            ax.plot(max(r.nse_median, a.xmin), y, "o", ms=9, mfc=blue, mec=fl.SURFACE, mew=1.5, zorder=4)
            if r.nse_median < a.xmin:
                ax.annotate(f"{r.nse_median:.2f}", (a.xmin, y), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=8, color=fl.INK2)
        ylabels = [f"{l}  ({int(size[l]):,})" if l in size else l for l in labs]
        if g == "donor":
            ylabels = [re.sub(r"^S0_global_all.*", "S0 all donors  (8,823)", l) for l in ylabels]
            s0 = pools.filter(regex=r"^S0_", axis=0)
            if len(s0):
                ax.axvline(s0.nse_median.iloc[0], color=fl.INK2, lw=1, ls=(0, (4, 3)), zorder=0)
        ax.set_yticks(range(len(labs)))
        ax.set_yticklabels(ylabels, fontsize=9)
        ax.set_ylim(-0.8, len(labs) - 0.2)
        ax.grid(axis="y", visible=False)
    ax0 = axes[0, 0]
    ax0.plot([], [], "o", ms=9, mfc=blue, mec=fl.SURFACE, label="model (line = 95% CI of the median)")
    if (t.role == "control").any():
        ax0.plot([], [], "o", ms=8, mfc=fl.SURFACE, mec=fl.INK2, mew=1.5, label="random donors, same pool size")
        ax0.plot([], [], color=fl.INK2, lw=1, ls=(0, (4, 3)), label="all donors (S0)")
    ax0.legend(fontsize=8, loc="lower right")
    axes[-1, 0].set_xlim(a.xmin - 0.02, xmax)
    axes[-1, 0].set_xlabel(f"median {'open-water' if a.season == 'ow' else 'all-season'} NSE. Every row is scored on "
                           f"the same {len(common)} Alaska gauges, all regimes (managed removed)")
    fig.suptitle("What moves skill in ungauged Alaska basins", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fl.stamp(fig, f"src/fig_levers.py --tier {a.tier}; single seed")
    fig.tight_layout(rect=(0, 0.015, 1, 0.975))
    tag = "openwater" if a.season == "ow" else "allseason"
    fl.save(fig, a.out, f"levers_{a.tier}_{tag}")
    t = t.sort_values(["group", "nse_median"], ascending=[True, False])
    t.to_csv(os.path.join(a.out, f"levers_{a.tier}_{tag}.csv"), index=False)
    pd.set_option("display.width", 200)
    fl.log(t.drop(columns="run").to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
