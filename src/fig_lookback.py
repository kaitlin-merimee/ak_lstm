#!/usr/bin/env python
"""Lookback length: 365 (h1024) vs 730 vs 1460 days at each stage, median NSE on the same gauges.

Stages: zero-shot (backbone run on Alaska, no Alaska training data), fine-tuned head-only (LOO),
fine-tuned head+LSTM (LOO), target gauge included (ceiling). Within a stage, every lookback that is scored is
plotted on the gauges common to all of them (n printed per stage), median with bootstrap 95% CI.
The csv also carries the paired difference vs 365 days (median, CI, win fraction, Wilcoxon p).
A stage is drawn only if 365 days and at least one longer lookback are scored; missing combos are printed.
  python src/fig_lookback.py [--season ow|all]
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

import figlib as fl

STAGES = [  # (label, regex for lookback run (\d+)=days, regex for the 365-day run)
    ("zero-shot", r"^lookback_c3_lb(\d+)_\d{4}_\d{6}$", r"^bench_c3_h1024_wd1e5_nse_v3_\d{4}_\d{6}$"),
    ("fine-tuned, head only (LOO)", r"^ft_t1_lb(\d+)_loo$", r"^ft_t1_h1024_loo$"),
    ("fine-tuned, head+LSTM (LOO)", r"^ft_t2_lb(\d+)_loo$", r"^ft_t2_h1024_loo$"),
    ("target gauge included", r"^ceiling_lookback_c3_lb(\d+)_", r"^ceiling_bench_c3_h1024"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="ow")
    ap.add_argument("--lookbacks", default="730,1460")
    ap.add_argument("--min-gauges", type=int, default=8)
    ap.add_argument("--out", default=fl.OUT_DIR)
    a = ap.parse_args()
    lbs = [int(x) for x in a.lookbacks.split(",")]
    days = [365] + lbs

    pg = fl.load_per_gauge(a.season)
    wide = pg.pivot(index="g", columns="run", values="nse")
    names = list(wide.columns)
    rows = []
    for stage, rx_lb, rx_base in STAGES:
        runs = {365: fl.match_one(rx_base, names, f"365-day, {stage}")}
        for lb in lbs:
            runs[lb] = next((n for n in names if (m := re.search(rx_lb, n)) and int(m.group(1)) == lb), None)
        for d, r in runs.items():
            if r is None:
                fl.log(f"  not scored: {d}-day, {stage}")
        runs = {d: r for d, r in runs.items() if r is not None}
        if 365 not in runs or len(runs) < 2:
            continue
        common = wide[list(runs.values())].dropna().index
        if len(common) < a.min_gauges:
            fl.log(f"  too few common gauges for {stage} (n={len(common)}); dropping the smallest run")
            continue
        for d, r in runs.items():
            x = wide.loc[common, r].to_numpy()
            lo, hi = fl.boot_median(x)
            row = {"stage": stage, "lookback_days": d, "run": r, "n_gauges": len(common),
                   "nse_median": float(np.median(x)), "ci_lo": lo, "ci_hi": hi}
            if d != 365:
                diff = wide.loc[common, r] - wide.loc[common, runs[365]]
                dlo, dhi = fl.boot_median(diff.to_numpy())
                row.update(delta_vs_365=diff.median(), delta_ci_lo=dlo, delta_ci_hi=dhi,
                           win_vs_365=float((diff > 0).mean()),
                           p_vs_365=wilcoxon(diff).pvalue if (diff != 0).any() else np.nan)
            rows.append(row)
    if not rows:
        raise SystemExit("no stage has 365 days plus a longer lookback scored - nothing to plot")
    t = pd.DataFrame(rows)
    fl.style(plt)
    stages = [s for s, _, _ in STAGES if s in set(t.stage)]
    fig, ax = plt.subplots(figsize=(9, 1.2 + 1.0 * len(stages)))
    off = {d: (i - (len(days) - 1) / 2) * 0.25 for i, d in enumerate(days)}
    cols = {365: fl.INK2, **{lb: fl.SERIES[i] for i, lb in enumerate(lbs)}}
    for d in days:
        s = t[t.lookback_days == d]
        if s.empty:
            continue
        y = np.array([stages.index(x) for x in s.stage]) + off[d]
        ax.hlines(y, s.ci_lo, s.ci_hi, color=cols[d], lw=2, alpha=0.45)
        ax.plot(s.nse_median, y, "o", ms=9, mfc=cols[d], mec=fl.SURFACE, mew=1.5, label=f"{d}-day lookback")
        for yy, r in zip(y, s.itertuples()):
            txt = f"{r.nse_median:.2f}"
            if d != 365:
                txt += f"   paired vs 365: {r.delta_vs_365:+.3f}, p={r.p_vs_365:.2f}"
            ax.annotate(txt, (r.ci_hi, yy), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8, color=fl.INK2)
    nlab = t.groupby("stage").n_gauges.first()
    ax.set_yticks(range(len(stages)))
    ax.set_yticklabels([f"{s}\n(n = {nlab[s]} gauges)" for s in stages])
    ax.set_ylim(len(stages) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    lo = min(0.0, float(t.ci_lo.min()) - 0.05)
    ax.set_xlim(lo, 1.25)
    ax.set_xlabel(f"median {'open-water' if a.season == 'ow' else 'all-season'} NSE (95% CI); "
                  f"within a row, all lookbacks on the same gauges")
    ax.set_title("Lookback length at each stage", pad=28)
    ax.legend(fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    fl.stamp(fig, "src/fig_lookback.py; single seed; managed removed")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    tag = "openwater" if a.season == "ow" else "allseason"
    fl.save(fig, a.out, f"lookback_{tag}")
    t.to_csv(os.path.join(a.out, f"lookback_{tag}.csv"), index=False)
    pd.set_option("display.width", 220)
    fl.log(t.drop(columns="run").to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
