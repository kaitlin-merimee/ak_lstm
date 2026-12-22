#!/usr/bin/env python
"""gate_hydrographs.py -- mean annual hydrographs (observed vs models) by group.

For each LOO held-out gauge (managed removed), the day-of-water-year mean of obs and of
each model is computed over the scoring window WY2011-2024, using ONLY days with an
observation (so obs and models average over identical days). Within a group, the line is
the median across gauges; the shaded band is the 25-75% range of the gauges' observed curves.

Groups: regime, Curran & Biles sub-regime, basin area, glacier %, elevation, delineation source.
Two versions of each figure: mm/d, and normalised by each gauge's observed mean flow (shape only).
Legend shows each model's median open-water NSE within the panel.
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T0 = "bench_c3_h1024_wd1e5_nse_v3_2609_003427"
RUNS = [("bench_fourier_ridge_loo", "Fourier (regionalised)", "#9a9993", (0, (4, 2))),
        (T0, "T0 zero-shot", "#9a9993", "-"),
        ("ft_t2_h1024_loo", "h1024 · head+LSTM", "#2a78d6", "-"),
        ("ft_t2_statics_embed_loo", "statics_embed · head+LSTM", "#eb6834", "-"),
        ("ft_t2_forecastable_loo", "forecastable · head+LSTM", "#1baf7a", "-")]
INK, MUTED, GRID = "#222222", "#6b6b66", "#e4e3de"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
MONTHS = [(1, "Oct"), (32, "Nov"), (62, "Dec"), (93, "Jan"), (124, "Feb"), (152, "Mar"), (183, "Apr"),
          (213, "May"), (244, "Jun"), (274, "Jul"), (305, "Aug"), (336, "Sep")]


def wy_day(d):
    start = pd.to_datetime((d.dt.year - (d.dt.month < 10)).astype(str) + "-10-01")
    return (d - start).dt.days + 1


def nse(o, s):
    return 1 - np.sum((o - s) ** 2) / np.sum((o - o.mean()) ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--common", default="results/common_gate_v4")
    ap.add_argument("--assign", default="data/protocol/basin_assignments_v4.csv")
    ap.add_argument("--attrs", default="data/attributes_v4/attributes_hydroatlas_akmaritime_eval_v1.csv")
    ap.add_argument("--managed", default="data/protocol/managed_flags_v4.csv")
    ap.add_argument("--out", default="results/eval_gate_v4/hydrographs")
    ap.add_argument("--smooth", type=int, default=7, help="centred rolling window (days) applied to the curves")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    obs = pd.read_parquet(os.path.join(a.common, "observations.parquet"))
    obs["gauge_id"] = obs.gauge_id.astype(str)
    obs["date"] = pd.to_datetime(obs.date)
    df = obs.dropna(subset=["obs"])
    runs = [r for r in RUNS if os.path.exists(os.path.join(a.common, f"{r[0]}.parquet"))]
    for run, *_ in runs:
        s = pd.read_parquet(os.path.join(a.common, f"{run}.parquet"))
        s["gauge_id"] = s.gauge_id.astype(str)
        s["date"] = pd.to_datetime(s.date)
        df = df.merge(s.rename(columns={"sim": run})[["gauge_id", "date", run]], on=["gauge_id", "date"], how="left")

    man = pd.read_csv(a.managed, dtype={"gauge_id": str})
    excl = set(man[man.action == "exclude"].gauge_id)
    have = df.dropna(subset=["ft_t2_h1024_loo"]).gauge_id.unique()
    gauges = sorted(g for g in have if g not in excl)
    df = df[df.gauge_id.isin(gauges)].copy()
    df["wyd"] = wy_day(df.date).clip(upper=365)
    df["ow"] = df.date.dt.month.between(4, 10)
    print(f"gauges: {len(gauges)} (managed excluded: {len(set(have) & excl)})")

    # per-gauge DOY climatologies and open-water NSE
    cols = ["obs"] + [r[0] for r in runs]
    clim = df.groupby(["gauge_id", "wyd"])[cols].mean()
    nse_t = {}
    for g, d in df[df.ow].groupby("gauge_id"):
        nse_t[g] = {r[0]: nse(d.obs.values, d[r[0]].values) for r in runs if d[r[0]].notna().all()}
    nse_t = pd.DataFrame(nse_t).T

    # gauge metadata
    asg = pd.read_csv(a.assign, dtype=str)
    asg["gauge_id"] = asg.basin_id.str.replace("akmaritime_", "", regex=False)
    meta = asg.set_index("gauge_id").reindex(gauges)
    at = pd.read_csv(a.attrs, dtype={"site_no": str})
    at["gauge_id"] = at.site_no.str.replace("akmaritime_", "", regex=False).str.zfill(8)
    at = at.set_index("gauge_id").reindex(gauges)
    M = pd.DataFrame(index=gauges)
    M["regime"] = meta.regime
    M["subregime"] = meta.subregime.fillna("unlabelled")
    area = meta.nhm_area_km2.astype(float)
    M["area"] = pd.cut(area, [0, 100, 500, 5000, 1e7], labels=["< 100 km²", "100–500 km²", "500–5,000 km²", "> 5,000 km²"])
    gl = pd.to_numeric(at.get("gla_pc_sse"), errors="coerce")
    M["glacier"] = pd.cut(gl, [-0.01, 1, 10, 25, 100], labels=["glacier < 1%", "1–10%", "10–25%", "> 25%"])
    el = pd.to_numeric(at.get("ele_mt_sav"), errors="coerce")
    q = el.quantile([1 / 3, 2 / 3]).values
    M["elevation"] = pd.cut(el, [-1, q[0], q[1], 1e5], labels=[f"< {q[0]:.0f} m", f"{q[0]:.0f}–{q[1]:.0f} m", f"> {q[1]:.0f} m"])
    M["delineation"] = np.where(meta.polygon_source == "usgs_ref", "USGS reference polygon", "NHM fabric polygon")
    obs_mean = df.groupby("gauge_id").obs.mean()
    M.to_csv(os.path.join(a.out, "gauge_groups.csv"))

    def panel(ax, gs, title, norm):
        c = clim.loc[clim.index.get_level_values(0).isin(gs)].copy()
        if norm:
            c = c.div(obs_mean.reindex(c.index.get_level_values(0)).values, axis=0)
        wide = {k: c[k].unstack(0).reindex(range(1, 366)) for k in cols}
        if a.smooth > 1:
            wide = {k: v.rolling(a.smooth, center=True, min_periods=1).mean() for k, v in wide.items()}
        x = np.arange(1, 366)
        ax.axvspan(183, 365, color="#f4f3ef", lw=0, zorder=0)
        ax.fill_between(x, wide["obs"].quantile(0.25, axis=1), wide["obs"].quantile(0.75, axis=1),
                        color="#cfcdc6", lw=0, alpha=0.7, label="observed, 25–75% of gauges", zorder=1)
        ax.plot(x, wide["obs"].median(axis=1), color=INK, lw=2.2, label="observed (median)", zorder=5)
        for run, lab, col, ls in runs:
            m = nse_t.reindex(gs)[run].median() if run in nse_t else np.nan
            ax.plot(x, wide[run].median(axis=1), color=col, lw=1.6, ls=ls, zorder=4,
                    label=f"{lab}  (NSE {m:.2f})")
        ax.set_title(f"{title}   n = {len(gs)}", loc="left", fontsize=9.5, color=INK)
        ax.set_xticks([m[0] for m in MONTHS], [m[1] for m in MONTHS])
        ax.set_xlim(1, 365)
        ax.grid(axis="y", color=GRID)
        ax.legend(frameon=False, fontsize=7, loc="upper left")

    groupings = [("regime", "Regime", ["melt", "snow", "rain"]),
                 ("subregime", "Curran & Biles sub-regime", None),
                 ("area", "Basin area", None), ("glacier", "Glacier cover", None),
                 ("elevation", "Mean elevation (terciles)", None), ("delineation", "Delineation source", None)]
    for col, gtitle, order in groupings:
        levels = order or [l for l in (M[col].cat.categories if hasattr(M[col], "cat") else sorted(M[col].dropna().unique()))]
        levels = [l for l in levels if (M[col] == l).sum() > 0]
        for norm in [False, True]:
            ncol = min(3, len(levels))
            nrow = int(np.ceil(len(levels) / ncol))
            fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.6 * nrow), squeeze=False)
            for ax, lev in zip(axes.ravel(), levels):
                panel(ax, list(M.index[M[col] == lev]), str(lev), norm)
            for ax in axes.ravel()[len(levels):]:
                ax.axis("off")
            for ax in axes[:, 0]:
                ax.set_ylabel("flow / gauge mean flow" if norm else "flow (mm/d)")
            unit = "normalised by each gauge's mean flow (shape)" if norm else "mm/d"
            fig.suptitle(f"Mean annual hydrograph by {gtitle[0].lower() + gtitle[1:]} — held-out gauges, managed removed, WY2011–2024, {unit}",
                         x=0.01, ha="left", fontsize=10.5)
            fig.text(0.01, 0.005, f"Lines = median across gauges of each gauge's day-of-water-year mean ({a.smooth}-day smoothed), on days with observations only. "
                     "Shaded columns = open-water season (Apr–Oct). NSE = median open-water NSE in the panel.", fontsize=7, color=MUTED)
            fig.tight_layout(rect=(0, 0.02, 1, 0.95))
            fn = f"hydro_{col}{'_norm' if norm else ''}.png"
            fig.savefig(os.path.join(a.out, fn), dpi=180)
            plt.close(fig)
            print(f"wrote {a.out}/{fn}")


if __name__ == "__main__":
    main()
