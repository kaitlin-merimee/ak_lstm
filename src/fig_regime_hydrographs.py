#!/usr/bin/env python
"""Mean annual hydrograph by regime for any set of scored runs.

Per gauge: mean flow per day of water year over WY2011-2024 (days with both obs and sim), 7-day smoothed.
Per panel: median across gauges; grey band = observed inter-quartile range across gauges.
Gauges: scored open-water gauges, managed removed, restricted to gauges present in EVERY plotted run
(so lines are comparable). Legend number = median open-water NSE on the panel's gauges (from per_gauge.csv).

  python src/fig_regime_hydrographs.py --name ladder \
      --run 'Fourier benchmark=^bench_fourier_ridge_loo$' --run 'zero-shot=^abl_c3_statics_embed' ...
--run LABEL=REGEX : regex on the predictions file name in results/common_gate_v4 (must match exactly one).
A label starting with 'Fourier' is drawn as the grey dashed benchmark. Missing runs are skipped with a note.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import figlib as fl

REGIMES = ["melt", "snow", "rain"]
MONTHS = ["Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep"]
MONTH_START = np.cumsum([0, 31, 30, 31, 31, 28, 31, 30, 31, 30, 31, 31]) + 1


def read_long(path, prefer):
    d = pd.read_parquet(path)
    if not {"date", "time"} & set(d.columns):
        d = d.reset_index()
    gcol = next((c for c in ["gauge_id", "basin_id", "basin"] if c in d.columns), None)
    tcol = next((c for c in ["date", "time"] if c in d.columns), None)
    cands = [prefer, f"q_{prefer}", f"streamflow_{prefer}", f"q{prefer}"]
    vcol = next((c for c in cands if c in d.columns), None) or next(
        (c for c in d.columns if c not in (gcol, tcol) and pd.api.types.is_numeric_dtype(d[c])), None)
    if None in (gcol, tcol, vcol):
        sys.exit(f"{path}: cannot find gauge/date/value columns in {list(d.columns)}")
    out = pd.DataFrame({"g": d[gcol].map(fl.gid), "date": pd.to_datetime(d[tcol]), prefer: d[vcol].astype(float)})
    return out


def climatology(df, col, smooth):
    """gauge x day-of-water-year (1..365) mean, circularly smoothed."""
    piv = df.pivot_table(index="g", columns="dowy", values=col, aggfunc="mean").reindex(columns=range(1, 366))
    if smooth > 1:
        k = smooth // 2
        a = piv.to_numpy()
        pad = np.concatenate([a[:, -k:], a, a[:, :k]], axis=1)
        sm = pd.DataFrame(pad).T.rolling(smooth, center=True, min_periods=1).mean().T.to_numpy()[:, k:-k]
        piv = pd.DataFrame(sm, index=piv.index, columns=piv.columns)
    return piv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=REGEX")
    ap.add_argument("--name", required=True, help="figure name suffix, e.g. ladder or donors")
    ap.add_argument("--common-dir", default=fl.COMMON_DIR)
    ap.add_argument("--out", default=fl.OUT_DIR)
    ap.add_argument("--start", default="2010-10-01")
    ap.add_argument("--end", default="2024-09-30")
    ap.add_argument("--smooth", type=int, default=7)
    ap.add_argument("--min-days", type=int, default=365)
    ap.add_argument("--norm", action="store_true", help="divide each gauge by its observed mean flow")
    ap.add_argument("--keep-managed", action="store_true")
    ap.add_argument("--note", default="", help="subtitle saying what the models are, e.g. 'all zero-shot'")
    a = ap.parse_args()

    pg = fl.load_per_gauge("ow", keep_managed=a.keep_managed)
    if "regime" not in pg.columns:
        sys.exit("per_gauge.csv has no 'regime' column")
    regime = pg.drop_duplicates("g").set_index("g")["regime"].astype(str).str.lower()

    files = {os.path.splitext(os.path.basename(f))[0]: f
             for f in glob.glob(os.path.join(a.common_dir, "**", "*.parquet"), recursive=True)}
    obs_name = next((n for n in files if n.lower().startswith("observation")), None)
    if obs_name is None:
        sys.exit(f"no observations parquet in {a.common_dir}")
    obs = read_long(files.pop(obs_name), "obs")
    obs = obs[(obs.date >= a.start) & (obs.date <= a.end) & obs.g.isin(regime.index)]

    runs = []  # (label, run name, sim climatology, per-gauge valid mask source)
    fl.log("runs:")
    for spec in a.run:
        label, rx = spec.split("=", 1)
        name = fl.match_one(rx, files, "predictions file")
        if name is None:
            continue
        sim = read_long(files[name], "sim")
        m = obs.merge(sim, on=["g", "date"], how="inner").dropna(subset=["obs", "sim"])
        wy_start = pd.to_datetime((m.date.dt.year - (m.date.dt.month < 10)).astype(str) + "-10-01")
        m["dowy"] = (m.date - wy_start).dt.days + 1
        m = m[m.dowy <= 365]
        n = m.groupby("g").size()
        m = m[m.g.isin(n[n >= a.min_days].index)]
        if m.empty:
            fl.log(f"  SKIP  {label}: no gauge with >= {a.min_days} paired days")
            continue
        runs.append((label, name, m))
        fl.log(f"  ok    {label:28s} {name}  ({m.g.nunique()} gauges)")
    if not runs:
        sys.exit("no runs to plot")

    common = set.intersection(*[set(m.g.unique()) for _, _, m in runs])
    fl.log(f"gauges common to all {len(runs)} runs: {len(common)}")
    fl.style(plt)
    fig, axes = plt.subplots(1, len(REGIMES), figsize=(15, 5.6), sharex=True)
    rows = []
    for ax, reg in zip(axes, REGIMES):
        gs = sorted(g for g in common if regime.get(g) == reg)
        ax.set_title(f"{reg}  (n = {len(gs)})")
        if not gs:
            ax.text(0.5, 0.5, "no gauges common to all runs", transform=ax.transAxes, ha="center", color=fl.MUTED)
            continue
        ci = 0
        for i, (label, name, m) in enumerate(runs):
            mm = m[m.g.isin(gs)]
            oc, sc = climatology(mm, "obs", a.smooth), climatology(mm, "sim", a.smooth)
            if a.norm:
                scale = oc.mean(axis=1)
                oc, sc = oc.div(scale, axis=0), sc.div(scale, axis=0)
            if i == 0:  # observations from the first run's paired days
                ax.fill_between(oc.columns, oc.quantile(0.25), oc.quantile(0.75), color="#d6d5d0", lw=0, zorder=1)
                for q in (0.25, 0.75):
                    ax.plot(oc.columns, oc.quantile(q), color=fl.MUTED, lw=0.8, zorder=1)
                ax.plot(oc.columns, oc.median(), color=fl.INK, lw=3.4, label="observed (band = IQR across gauges)", zorder=6)
            nse = pg[(pg.run == name) & pg.g.isin(gs)]["nse"]
            lab = f"{label}  ({nse.median():.2f})" if len(nse) else label
            if label.lower().startswith("fourier"):
                ax.plot(sc.columns, sc.median(), color=fl.INK2, lw=1.1, ls=(0, (4, 2)), label=lab, zorder=3)
            else:
                ax.plot(sc.columns, sc.median(), color=fl.SERIES[ci % len(fl.SERIES)], lw=1.3, label=lab, zorder=4)
                ci += 1
            rows.append({"regime": reg, "label": label, "run": name, "n_gauges": len(gs),
                         "nse_ow_median": nse.median() if len(nse) else np.nan,
                         "sim_over_obs_volume": float(sc.median().sum() / oc.median().sum())})
        ax.set_xticks(MONTH_START)
        ax.set_xticklabels(MONTHS)
        ax.set_xlim(1, 365)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2,
                  title="(median open-water NSE on these gauges)", title_fontsize=7.5)
    axes[0].set_ylabel("flow / mean observed flow" if a.norm else "streamflow (mm/d)")
    fig.suptitle(f"Mean annual hydrograph by regime, WY{int(a.start[:4]) + 1}-{a.end[:4]} "
                 f"(median across gauges; managed removed)" + (f"\n{a.note}" if a.note else ""), x=0.01, ha="left", fontsize=12, fontweight="bold")
    fl.stamp(fig, f"src/fig_regime_hydrographs.py --name {a.name}")
    fig.tight_layout(rect=(0, 0.02, 1, 0.92 if a.note else 0.95))
    stem = f"hydro_regime_{a.name}" + ("_norm" if a.norm else "")
    fl.save(fig, a.out, stem)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, stem + ".csv"), index=False)
    fl.log(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
