#!/usr/bin/env python
"""gate_report.py -- scorecard + figures for the v4 fine-tune gate, read against
Common Evaluation Protocol v0.41.

Reads the eval_protocol.py outputs in results/eval_gate_v4/ (no rescoring) and writes
results/eval_gate_v4/report/: report.txt, scorecard.csv, gauge_categories.csv,
gate_long.csv and fig1..fig6 PNGs.

Protocol points this script follows
  * All LOO / spatial5 gate runs are protocol TIER 1 (target held out). The gate's
    t1/t2/t3 are fine-tuning DEPTH (head / +LSTM / +embedding), labelled as such.
  * Open water primary, all-season secondary; n reported with every statistic (s4).
  * Rain (n small) reported descriptively only (s4).
  * A difference is "real" only if it exceeds the water-year bootstrap AND the seed
    spread (s9). The gate is single-seed, so verdicts here are PROVISIONAL; the
    report lists the configs that need seed replicates before the architecture is locked.
  * dNSE vs day-of-year climatology uses the gauge's own record -> a Tier-2 reference
    (s7); shown, but labelled as not a fair Tier-1 benchmark.
  * Normalised nNSE / nKGE / nPBIAS as CDFs across gauges (s9).
"""
import argparse, os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.stats import wilcoxon

T0 = "bench_c3_h1024_wd1e5_nse_v3_2609_003427"
DEPTH = {"t0": "T0 zero-shot", "t1": "head", "t2": "head+LSTM", "t3": "head+LSTM+embed"}
ORDER = ["h1024", "fconly", "fcstatics", "fcstatics_embed", "statics_embed", "ealstm",
         "lb730", "lb1460", "forecastable", "nosve", "nosoil"]
FAMILY = {"h1024": "statics set", "fconly": "statics set", "fcstatics": "statics set",
          "fcstatics_embed": "statics handling", "statics_embed": "statics handling",
          "ealstm": "statics handling", "lb730": "lookback", "lb1460": "lookback",
          "forecastable": "input ablation", "nosve": "input ablation", "nosoil": "input ablation"}
FAM_COL = {"statics set": "#2a78d6", "statics handling": "#eb6834",
           "lookback": "#1baf7a", "input ablation": "#6250d6"}
REG_COL = {"melt": "#2a78d6", "snow": "#eb6834", "rain": "#1baf7a"}
NESTED = {"21028": "Susitna", "21093": "Matanuska/Knik", "28835": "Chilkat"}
INK, MUTED, GRID = "#222222", "#6b6b66", "#e4e3de"
TIE = 0.02          # |dNSE| below this counts as a tie in win/tie/loss counts
NBOOT = 2000
rng = np.random.default_rng(42)

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 100})


# ----------------------------------------------------------------------------- io
def parse(run):
    if run == T0:
        return "h1024", "t0", "t0"
    m = re.match(r"ft_(t[123])_(.+)_(loo|spatial5|alleligible)$", str(run))
    return (m.group(2), m.group(1), m.group(3)) if m else (None, None, None)


def truthy(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def load(ev):
    frames = []
    for sub in ["loo_vs_t0", "spatial5_vs_t0", "alleligible_vs_t0"]:
        f = os.path.join(ev, sub, "per_gauge.csv")
        if not os.path.exists(f):
            print(f"  (missing {f})")
            continue
        d = pd.read_csv(f, dtype={"gauge_id": str})
        d["src"] = sub
        frames.append(d)
    pg = pd.concat(frames, ignore_index=True)
    pg = pg[~((pg.run == T0) & (pg.src != "loo_vs_t0"))]
    parsed = pg.run.map(parse)
    pg["base"] = [p[0] for p in parsed]
    pg["depth"] = [p[1] for p in parsed]
    pg["scheme"] = [p[2] for p in parsed]
    pg = pg[pg.base.notna()]
    pg = pg[truthy(pg.scored) & pg.nse.notna()].copy()
    pg["gauge_id"] = pg.gauge_id.str.replace("akmaritime_", "", regex=False)
    pg["river_system"] = pg.river_system.map(lambda x: "" if pd.isna(x) else str(int(float(x))))

    pr = []
    for sub in sorted(os.listdir(ev)):
        f = os.path.join(ev, sub, "paired_vs_baseline.csv")
        if os.path.exists(f):
            d = pd.read_csv(f)
            d["src"] = sub
            pr.append(d)
    pr = pd.concat(pr, ignore_index=True) if pr else pd.DataFrame()
    return pg, pr


def run_name(base, depth, scheme):
    return T0 if depth == "t0" else f"ft_{depth}_{base}_{scheme}"


# ---------------------------------------------------------------------- statistics
def vec(pg, run, season="ow", metric="nse"):
    d = pg[(pg.run == run) & (pg.season == season)]
    return d.set_index("gauge_id")[metric].dropna()


def paired(pg, a, b, season="ow", metric="nse"):
    x, y = vec(pg, a, season, metric), vec(pg, b, season, metric)
    g = x.index.intersection(y.index)
    return (x[g] - y[g]).sort_index()


def boot_ci(d):
    if len(d) < 3:
        return np.nan, np.nan
    v = d.values
    meds = np.median(v[rng.integers(0, len(v), (NBOOT, len(v)))], axis=1)
    return np.percentile(meds, 2.5), np.percentile(meds, 97.5)


def wpval(d):
    d = d[d != 0]
    if len(d) < 6:
        return np.nan
    try:
        return wilcoxon(d.values).pvalue
    except ValueError:
        return np.nan


def wy_ci(pr, src, run, metric="nse", group="all"):
    """water-year bootstrap CI on the paired median from eval_protocol (if present)"""
    if pr.empty:
        return None
    r = pr[(pr.src == src) & (pr.run == run) & (pr.metric == metric) & (pr.group == group)]
    if r.empty:
        return None
    r = r.iloc[0]
    return dict(n=int(r.n_paired), med=r.median_diff, lo=r.ci_lo, hi=r.ci_hi, p=r.wilcoxon_p)


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.maximum.accumulate((m - np.arange(m)) * p[ok][idx])
    tmp = np.empty(m)
    tmp[idx] = np.minimum(adj, 1.0)
    out[ok] = tmp
    return out


def verdict(med, lo, hi):
    if np.isnan(lo):
        return "n/a"
    if lo > 0:
        return "better"
    if hi < 0:
        return "worse"
    return "indistinguishable"


# ------------------------------------------------------------------------ analysis
def configs(pg, scheme="loo"):
    d = pg[pg.scheme == scheme][["base", "depth"]].drop_duplicates()
    d["o"] = d.base.map(lambda b: ORDER.index(b) if b in ORDER else 99)
    return [tuple(r) for r in d.sort_values(["o", "depth"])[["base", "depth"]].values]


def ref_for(depth, have):
    """h1024 at the same depth; T3 compares to h1024 head+LSTM (h1024 has no embedding)"""
    if ("h1024", depth) in have:
        return depth
    return "t2"


def scorecard(pg, pr):
    have = set(configs(pg, "loo"))
    rows = []
    for base, depth in [("h1024", "t0")] + sorted(have, key=lambda c: (ORDER.index(c[0]) if c[0] in ORDER else 99, c[1])):
        r = run_name(base, depth, "loo")
        ow = pg[(pg.run == r) & (pg.season == "ow")]
        al = pg[(pg.run == r) & (pg.season == "all")]
        row = dict(base=base, depth=depth, family=FAMILY.get(base, ""), run=r,
                   n_ow=len(ow), nse=ow.nse.median(), kge=ow.kge.median(),
                   lognse=ow.lognse.median(), nnse=ow.nnse.median(), pbias=ow.pbias.median(),
                   frac_nse_pos=(ow.nse > 0).mean(), dnse_clim=ow.dnse.median(),
                   frac_beats_clim=(ow.dnse > 0).mean(), kge_all=al.kge.median(), n_all=len(al))
        for reg in ["melt", "snow", "rain"]:
            s = ow[ow.regime == reg]
            row[f"nse_{reg}"], row[f"n_{reg}"] = s.nse.median(), len(s)
        if depth != "t0":
            # vs T0 (does fine-tuning help) -- WY bootstrap from eval_protocol
            w = wy_ci(pr, "loo_vs_t0", r)
            d0 = paired(pg, r, T0)
            row.update(d_t0=d0.median(), d_t0_lo=w["lo"] if w else boot_ci(d0)[0],
                       d_t0_hi=w["hi"] if w else boot_ci(d0)[1], d_t0_p=wpval(d0),
                       d_t0_ci="WY" if w else "gauge")
            # vs h1024 at the same depth
            rd = ref_for(depth, have)
            ref = run_name("h1024", rd, "loo")
            row["ref"] = f"h1024 {DEPTH[rd]}"
            if r != ref:
                dd = paired(pg, r, ref)
                w = wy_ci(pr, f"loo_vs_h1024_{rd}", r) if rd == depth else None
                lo, hi = (w["lo"], w["hi"]) if w else boot_ci(dd)
                row.update(n_pair=len(dd), d_ref=dd.median(), d_ref_lo=lo, d_ref_hi=hi,
                           d_ref_p=wpval(dd), d_ref_ci="WY" if w else "gauge",
                           win=(dd > TIE).sum(), tie=(dd.abs() <= TIE).sum(), loss=(dd < -TIE).sum(),
                           verdict=verdict(dd.median(), lo, hi))
                da = paired(pg, r, ref, "all", "kge")
                row["d_ref_kge_all"] = da.median()
            # spatial5 -- same config, and gap
            s5 = run_name(base, depth, "spatial5")
            s5o = pg[(pg.run == s5) & (pg.season == "ow")]
            row["n_sp5"], row["nse_sp5"] = len(s5o), s5o.nse.median()
            if len(s5o):
                g = paired(pg, r, s5)
                row["gap_loo_minus_sp5"], row["n_gap"] = g.median(), len(g)
                ref5 = run_name("h1024", rd, "spatial5")
                if s5 != ref5:
                    row["d_ref_sp5"] = paired(pg, s5, ref5).median()
        rows.append(row)
    sc = pd.DataFrame(rows)
    # Holm across the architecture/input comparisons at each depth
    sc["d_ref_p_holm"] = np.nan
    for dep in sc.depth.unique():
        m = (sc.depth == dep) & sc.d_ref_p.notna() if "d_ref_p" in sc else None
        if m is not None and m.any():
            sc.loc[m, "d_ref_p_holm"] = holm(sc.loc[m, "d_ref_p"].values)
    return sc


def depth_table(pg):
    have = set(configs(pg, "loo"))
    rows = []
    for base in ORDER:
        for a, b in [("t2", "t1"), ("t3", "t2")]:
            if (base, a) in have and (base, b) in have:
                d = paired(pg, run_name(base, a, "loo"), run_name(base, b, "loo"))
                lo, hi = boot_ci(d)
                rows.append(dict(base=base, step=f"{DEPTH[b]} -> {DEPTH[a]}", hi_depth=a, lo_depth=b,
                                 n=len(d), med=d.median(), lo=lo, hi=hi, p=wpval(d),
                                 frac_up=(d > 0).mean()))
    return pd.DataFrame(rows)


def chosen_depth(dt, base):
    """protocol-style rule: a deeper fine-tune wins only if paired p < 0.05 and median > 0"""
    pick = "t1"
    for a, b in [("t2", "t1"), ("t3", "t2")]:
        r = dt[(dt.base == base) & (dt.hi_depth == a) & (dt.lo_depth == b)]
        if len(r) and b == pick and r.p.iloc[0] < 0.05 and r.med.iloc[0] > 0:
            pick = a
    return pick


def gauge_categories(pg, assign, ref_run, loo_runs):
    ow = pg[(pg.season == "ow") & pg.run.isin(loo_runs)]
    wide = ow.pivot_table(index="gauge_id", columns="run", values="nse")
    ref = wide[ref_run] if ref_run in wide else wide.iloc[:, 0]
    t0 = vec(pg, T0)
    meta = pg[pg.season == "ow"].drop_duplicates("gauge_id").set_index("gauge_id")[["regime", "Kfold_group", "river_system"]]
    out = pd.DataFrame({"nse_ref": ref, "nse_t0": t0.reindex(wide.index),
                        "nse_best": wide.max(axis=1), "best_run": wide.idxmax(axis=1),
                        "nse_range": wide.max(axis=1) - wide.min(axis=1)})
    out = out.join(meta)
    out["category"] = pd.cut(out.nse_ref, [-np.inf, 0, 0.5, np.inf], labels=["poor (<0)", "fair (0-0.5)", "good (>=0.5)"])
    out["fails_everywhere"] = out.nse_best < 0
    out["architecture_sensitive"] = out.nse_range > 0.5
    out["nested_system"] = out.river_system.map(lambda s: NESTED.get(s, ""))
    if assign is not None:
        out = out.join(assign[["station_nm"]], how="left")
    return out.sort_values(["regime", "nse_ref"])


# -------------------------------------------------------------------------- figures
def short(base, depth):
    return f"{base} · {DEPTH[depth]}"


def fig_scorecard(sc, path):
    cols = [("n_ow", "n", "count"), ("nse", "NSE", "level"), ("kge", "KGE", "level"),
            ("lognse", "logNSE", "level"), ("d_t0", "ΔNSE\nvs T0", "delta"),
            ("d_ref", "ΔNSE vs h1024\nsame depth", "delta"), ("wtl", "win/tie/loss\nvs h1024", "text"),
            ("nse_melt", "NSE\nmelt", "level"), ("nse_snow", "NSE\nsnow", "level"),
            ("nse_rain", "NSE rain\n(descr.)", "level"), ("nse_sp5", "NSE\nspatial5", "level"),
            ("gap_loo_minus_sp5", "LOO −\nspatial5", "delta"), ("kge_all", "KGE\nall-season", "level"),
            ("dnse_clim", "ΔNSE vs DOY\nclim (T2 ref)", "delta")]
    sc = sc.copy()
    sc["wtl"] = [f"{int(w)}/{int(t)}/{int(l)}" if pd.notna(w) else "" for w, t, l in
                 zip(sc.get("win", np.nan), sc.get("tie", np.nan), sc.get("loss", np.nan))]
    nr, nc = len(sc), len(cols)
    fig, ax = plt.subplots(figsize=(1.0 * nc + 2.6, 0.36 * nr + 1.6))
    blues = plt.get_cmap("Blues")
    div = plt.get_cmap("RdBu")
    for j, (c, lab, kind) in enumerate(cols):
        v = sc[c] if c in sc else pd.Series([np.nan] * nr)
        if kind == "level":
            num = pd.to_numeric(v, errors="coerce")
            lo, hi = np.nanpercentile(num, 5) if num.notna().any() else 0, np.nanpercentile(num, 95) if num.notna().any() else 1
        for i in range(nr):
            x = v.iloc[i]
            fc = "#ffffff"
            if kind == "level" and pd.notna(x):
                fc = blues(0.12 + 0.6 * np.clip((x - lo) / (hi - lo + 1e-9), 0, 1))
            elif kind == "delta" and pd.notna(x):
                fc = div(0.5 + 0.45 * np.clip(x / 0.2, -1, 1))
            ax.add_patch(Rectangle((j, i), 0.96, 0.92, color=fc, lw=0))
            if kind == "text":
                s = str(x)
            elif pd.isna(x):
                s = "—"
            elif kind == "count":
                s = f"{int(x)}"
            else:
                s = f"{x:+.2f}" if kind == "delta" else f"{x:.2f}"
            ax.text(j + 0.48, i + 0.46, s, ha="center", va="center", fontsize=7.5, color=INK)
    labels = []
    for _, r in sc.iterrows():
        mark = {"better": "▲ ", "worse": "▼ ", "indistinguishable": "● "}.get(r.get("verdict", ""), "   ")
        labels.append(f"{mark}{short(r.base, r.depth)}")
    ax.set_yticks(np.arange(nr) + 0.46, labels, fontsize=8)
    ax.set_xticks(np.arange(nc) + 0.48, [c[1] for c in cols], fontsize=7.5)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.set_xlim(0, nc)
    ax.set_ylim(nr, 0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Fine-tune gate scorecard — protocol Tier 1 (target held out), LOO, open water (medians over scored gauges)",
                 fontsize=10, loc="left", pad=40)
    fig.text(0.01, 0.01, "▲/▼ = median ΔNSE vs h1024 at the same depth with a 95% CI that excludes zero (water-year bootstrap where available); "
             "● = indistinguishable. Single seed — provisional until seed replicates (protocol §9).\n"
             f"Δ colours: blue = better, red = worse, saturating at ±0.2. Ties |Δ| ≤ {TIE}. "
             "DOY climatology uses each gauge's own record, so it is a Tier-2 reference (§7), not a fair Tier-1 benchmark.",
             fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_depth(pg, dt, path):
    bases = [b for b in ORDER if b in dt.base.values]
    rows = []
    for b in bases:
        for _, r in dt[dt.base == b].iterrows():
            rows.append((b, r))
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.4))
    for i, (b, r) in enumerate(rows):
        d = paired(pg, run_name(b, r.hi_depth, "loo"), run_name(b, r.lo_depth, "loo"))
        y = i + rng.uniform(-0.15, 0.15, len(d))
        ax.scatter(np.clip(d.values, -1, 1), y, s=10, color=FAM_COL[FAMILY[b]], alpha=0.45, lw=0)
        ax.plot([r.lo, r.hi], [i, i], color=INK, lw=2)
        ax.plot(r.med, i, "o", color=INK, ms=6, mec="white", mew=1.5)
        sig = "p<0.05" if r.p < 0.05 else f"p={r.p:.2f}"
        ax.text(1.05, i, f"{r.med:+.3f}  {sig}  (n={r.n})", va="center", fontsize=7.5, color=INK)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(rows)), [f"{b}: {r.step}" for b, r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Paired ΔNSE per gauge, open water (deeper − shallower); clipped at ±1")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_title("Does fine-tuning deeper help?  LOO, protocol Tier 1", loc="left", fontsize=10)
    fig.text(0.01, 0.01, "Dots = gauges; black = median with gauge-bootstrap 95% CI; p = paired Wilcoxon. Rule: go deeper only if p < 0.05 and median > 0.",
             fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 0.86, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_forest(pg, sc, path):
    d = sc[sc.d_ref.notna()].copy()
    depths = [x for x in ["t1", "t2", "t3"] if x in d.depth.values]
    fig, axes = plt.subplots(1, len(depths), figsize=(4.0 * len(depths), 0.38 * d.groupby("depth").size().max() + 1.8), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, dep in zip(axes, depths):
        s = d[d.depth == dep].reset_index(drop=True)
        for i, r in s.iterrows():
            ref = run_name("h1024", ref_for(dep, set(configs(pg))), "loo")
            g = paired(pg, r.run, ref)
            ax.scatter(np.clip(g.values, -0.6, 0.6), i + rng.uniform(-0.15, 0.15, len(g)), s=8,
                       color=FAM_COL[r.family], alpha=0.35, lw=0)
            ax.plot([r.d_ref_lo, r.d_ref_hi], [i, i], color=FAM_COL[r.family], lw=2.5)
            ax.plot(r.d_ref, i, "o", color=FAM_COL[r.family], ms=7, mec="white", mew=1.5)
            star = "*" if r.verdict in ("better", "worse") else ""
            ax.text(0.62, i, f"{r.d_ref:+.3f}{star}", va="center", fontsize=7.5, color=INK)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_yticks(range(len(s)), s.base)
        ax.set_ylim(len(s) - 0.5, -0.5)
        ax.set_xlim(-0.6, 0.6)
        ax.grid(axis="x", color=GRID, lw=0.6)
        rd = ref_for(dep, set(configs(pg)))
        ax.set_title(f"{DEPTH[dep]}  (vs h1024 {DEPTH[rd]})", fontsize=9, loc="left")
        ax.set_xlabel("ΔNSE vs h1024, open water")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f) for f, c in FAM_COL.items()]
    fig.legend(handles=handles, loc="lower right", ncol=4, frameon=False, fontsize=7.5)
    fig.suptitle("Architecture and input set vs h1024 at the same fine-tuning depth — LOO, protocol Tier 1", x=0.01, ha="left", fontsize=10)
    fig.text(0.01, 0.01, "Line = 95% CI on the paired median (water-year bootstrap for head / head+LSTM; gauge bootstrap for +embed). * = CI excludes 0. "
             "Dots = gauges (clipped ±0.6). Single seed.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_cdfs(pg, runs, labels, path):
    cols = ["#6b6b66", "#2a78d6", "#eb6834", "#1baf7a"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, (m, lab) in zip(axes, [("nnse", "nNSE = 1/(2 − NSE)"), ("nkge", "nKGE = 1/(2 − KGE)"), ("npbias", "nPBIAS = 1 − |PBIAS|/100")]):
        for k, (r, l) in enumerate(zip(runs, labels)):
            v = np.sort(vec(pg, r, "ow", m).values)
            if len(v):
                ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=cols[k % 4], lw=2, label=f"{l} (n={len(v)})")
        ax.set_xlabel(lab)
        ax.grid(color=GRID, lw=0.6)
    axes[0].set_ylabel("Fraction of gauges ≤ x")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle("Normalised metrics across gauges, open water (protocol §9; read against Walters et al. 2026)", x=0.01, ha="left", fontsize=10)
    fig.text(0.01, 0.01, "T0 is scored on all open-water gauges; fine-tunes on the LOO held-out gauges only, so n differs.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_gauges(pg, cat, runs, path):
    ow = pg[(pg.season == "ow") & pg.run.isin(runs)]
    wide = ow.pivot_table(index="gauge_id", columns="run", values="nse").reindex(columns=runs)
    cat = cat[cat.index.isin(wide.index)].copy()
    cat["rorder"] = cat.regime.map({"melt": 0, "snow": 1, "rain": 2}).fillna(3)
    cat = cat.sort_values(["rorder", "nse_ref"], ascending=[True, False])
    wide = wide.loc[cat.index]
    nr, nc = wide.shape
    fig, ax = plt.subplots(figsize=(0.42 * nc + 4.5, 0.2 * nr + 2.2))
    im = ax.imshow(np.clip(wide.values, -1, 1), cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    lab = []
    for g, r in cat.iterrows():
        nm = str(r.get("station_nm", "")).title()[:26] if pd.notna(r.get("station_nm", np.nan)) else ""
        flag = (" ✕" if r.fails_everywhere else "") + (f" [{r.nested_system}]" if r.nested_system else "")
        lab.append(f"{g} {nm}{flag}")
    ax.set_yticks(range(nr), lab, fontsize=6.5)
    xl = []
    for r in runs:
        b, d, _ = parse(r)
        xl.append("T0 h1024" if d == "t0" else f"{b} {DEPTH[d]}")
    ax.set_xticks(range(nc), xl, rotation=60, ha="right", fontsize=7)
    # regime separators + labels
    reg = cat.regime.values
    for i in range(1, nr):
        if reg[i] != reg[i - 1]:
            ax.axhline(i - 0.5, color=INK, lw=1.2)
    for rg in ["melt", "snow", "rain"]:
        idx = np.where(reg == rg)[0]
        if len(idx):
            ax.text(nc - 0.3, idx.mean(), f" {rg}\n n={len(idx)}", va="center", fontsize=8, color=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.12)
    cb.set_label("NSE, open water (clipped ±1)")
    ax.set_title("Per-gauge NSE by configuration — LOO held-out gauges, open water", loc="left", fontsize=10)
    fig.text(0.01, 0.005, "Rows sorted by regime, then reference-config NSE. ✕ = NSE < 0 in every configuration (look at data / delineation before architecture). "
             "[ ] = nested river system.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_scheme_and_t0(pg, sc, ref_run, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    # (a) LOO - spatial5 gap per config
    d = sc[sc.get("gap_loo_minus_sp5", pd.Series(dtype=float)).notna()].reset_index(drop=True)
    ax = axes[0]
    for i, r in d.iterrows():
        g = paired(pg, r.run, run_name(r.base, r.depth, "spatial5"))
        lo, hi = boot_ci(g)
        ax.plot([lo, hi], [i, i], color=FAM_COL[r.family], lw=2.5)
        ax.plot(r.gap_loo_minus_sp5, i, "o", color=FAM_COL[r.family], ms=6, mec="white", mew=1.2)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(d)), [short(b, t) for b, t in zip(d.base, d.depth)], fontsize=7)
    ax.set_ylim(len(d) - 0.5, -0.5)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("Median paired ΔNSE, LOO − spatial5")
    ax.set_title("(a) Scheme gap: neighbour-gauge benefit", loc="left", fontsize=9)
    # (b) reference config LOO vs spatial5 per gauge, nested systems highlighted
    ax = axes[1]
    b, dep, _ = parse(ref_run)
    s5 = run_name(b, dep, "spatial5")
    x, y = vec(pg, s5), vec(pg, ref_run)
    g = x.index.intersection(y.index)
    meta = pg[pg.season == "ow"].drop_duplicates("gauge_id").set_index("gauge_id")
    nested = meta.reindex(g).river_system.map(lambda s: s in NESTED)
    ax.plot([-1, 1], [-1, 1], color=MUTED, lw=1, ls="--")
    ax.scatter(np.clip(x[g][~nested], -1, 1), np.clip(y[g][~nested], -1, 1), s=22, color="#2a78d6", label="other gauges", lw=0)
    ax.scatter(np.clip(x[g][nested], -1, 1), np.clip(y[g][nested], -1, 1), s=30, color="#eb6834",
               label="nested systems (Susitna, Mat/Knik, Chilkat)", lw=0.8, edgecolor="white")
    ax.set_xlabel(f"spatial5 NSE (whole region held out)")
    ax.set_ylabel("LOO NSE (only the gauge held out)")
    ax.set_title(f"(b) {b} · {DEPTH[dep]}, n={len(g)}", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.grid(color=GRID, lw=0.6)
    # (c) does fine-tuning help: T0 vs reference config
    ax = axes[2]
    x, y = vec(pg, T0), vec(pg, ref_run)
    g = x.index.intersection(y.index)
    reg = meta.reindex(g).regime
    ax.plot([-1, 1], [-1, 1], color=MUTED, lw=1, ls="--")
    for rg, c in REG_COL.items():
        m = reg == rg
        ax.scatter(np.clip(x[g][m], -1, 1), np.clip(y[g][m], -1, 1), s=24, color=c, label=f"{rg} (n={m.sum()})", lw=0)
    up = (y[g] > x[g]).sum()
    ax.text(-0.95, 0.9, f"{up}/{len(g)} gauges improve", fontsize=8, color=INK)
    ax.set_xlabel("T0 zero-shot NSE")
    ax.set_ylabel(f"Fine-tuned NSE ({b} · {DEPTH[dep]}, LOO)")
    ax.set_title("(c) Fine-tuning vs T0, same gauges", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.grid(color=GRID, lw=0.6)
    for a in axes[1:]:
        a.set_xlim(-1.02, 1.02)
        a.set_ylim(-1.02, 1.02)
    fig.text(0.01, 0.01, "Open water. Values clipped at −1. (a) CI = gauge bootstrap. Rain n is small — descriptive only (protocol §4).", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="results/eval_gate_v4")
    ap.add_argument("--assign", default="data/protocol/basin_assignments_v4.csv")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.eval, "report")
    os.makedirs(out, exist_ok=True)

    pg, pr = load(a.eval)
    assign = None
    if os.path.exists(a.assign):
        assign = pd.read_csv(a.assign, dtype=str)
        assign["gauge_id"] = assign.basin_id.str.replace("akmaritime_", "", regex=False)
        assign = assign.set_index("gauge_id")

    cols = ["run", "base", "depth", "scheme", "gauge_id", "season", "n_days", "nse", "kge", "r", "alpha", "beta",
            "pbias", "lognse", "dnse", "nnse", "nkge", "npbias", "regime", "Kfold_group", "river_system"]
    pg[[c for c in cols if c in pg]].to_csv(os.path.join(out, "gate_long.csv"), index=False)

    sc = scorecard(pg, pr)
    dt = depth_table(pg)
    sc.to_csv(os.path.join(out, "scorecard.csv"), index=False)
    dt.to_csv(os.path.join(out, "depth_tests.csv"), index=False)

    # ---- decision (provisional, single seed)
    have = set(configs(pg, "loo"))
    pick = {b: chosen_depth(dt, b) for b in ORDER if (b, "t1") in have}
    ref_dep = pick.get("h1024", "t1")
    ref_run = run_name("h1024", ref_dep, "loo")
    cand = []
    for b, dep in pick.items():
        if b == "h1024":
            continue
        r = sc[(sc.base == b) & (sc.depth == dep)]
        if not len(r):
            continue
        r = r.iloc[0]
        g = paired(pg, r.run, ref_run)
        if dep == ref_dep and pd.notna(r.get("d_ref_lo")):
            lo, hi, src = r.d_ref_lo, r.d_ref_hi, r.d_ref_ci
        else:
            (lo, hi), src = boot_ci(g), "gauge"
        g5 = paired(pg, run_name(b, dep, "spatial5"), run_name("h1024", ref_dep, "spatial5"))
        ga = paired(pg, r.run, ref_run, "all", "kge")
        cand.append(dict(base=b, depth=dep, n=len(g), med=g.median(), lo=lo, hi=hi, ci=src, p=wpval(g),
                         sp5=g5.median() if len(g5) else np.nan, kge_all=ga.median() if len(ga) else np.nan,
                         verdict=verdict(g.median(), lo, hi)))
    cand = pd.DataFrame(cand)
    if len(cand):
        cand["p_holm"] = holm(cand.p.values)
        cand["guards_ok"] = (cand.sp5.fillna(0) >= -TIE) & (cand.kge_all.fillna(0) >= -TIE)
        cand = cand.sort_values("med", ascending=False)
        winners = cand[(cand.verdict == "better") & cand.guards_ok]
    else:
        winners = cand
    if len(winners):
        w = winners.iloc[0]
        prov = run_name(w.base, w.depth, "loo")
    else:
        prov = ref_run

    cat = gauge_categories(pg, assign, prov, [run_name(b, d, "loo") for b, d in have])
    cat.to_csv(os.path.join(out, "gauge_categories.csv"))

    # ---- figures
    fig_scorecard(sc, os.path.join(out, "fig1_scorecard.png"))
    if len(dt):
        fig_depth(pg, dt, os.path.join(out, "fig2_depth.png"))
    fig_forest(pg, sc, os.path.join(out, "fig3_vs_h1024.png"))
    cdf_runs = [T0, run_name("h1024", "t1", "loo"), run_name("h1024", "t2", "loo")]
    cdf_lab = ["T0 h1024", "h1024 · head", "h1024 · head+LSTM"]
    if prov not in cdf_runs:
        b, d, _ = parse(prov)
        cdf_runs.append(prov)
        cdf_lab.append(f"{b} · {DEPTH[d]}")
    fig_cdfs(pg, cdf_runs, cdf_lab, os.path.join(out, "fig4_normalised_cdfs.png"))
    hm_runs = [T0] + [run_name(b, d, "loo") for b, d in sorted(have, key=lambda c: (c[1], ORDER.index(c[0]) if c[0] in ORDER else 99))]
    fig_gauges(pg, cat, hm_runs, os.path.join(out, "fig5_gauge_heatmap.png"))
    fig_scheme_and_t0(pg, sc, prov, os.path.join(out, "fig6_scheme_gap_and_t0.png"))

    # ---- text report
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    L = []
    P = L.append
    P("=" * 100)
    P("v4 fine-tune gate — report against Common Evaluation Protocol v0.41")
    P("All LOO / spatial5 gate runs are protocol TIER 1. Gate t1/t2/t3 = fine-tuning DEPTH (head / +LSTM / +embed).")
    P("Single seed: every verdict below is PROVISIONAL (protocol s9 requires exceeding WY bootstrap AND seed spread).")
    P("=" * 100)
    P("\n[0] Counts (check against assignment table)")
    for sch in ["loo", "spatial5", "alleligible"]:
        n = pg[(pg.scheme == sch) & (pg.season == "ow")].groupby("run").size()
        if len(n):
            P(f"  {sch:12s} open-water gauges per run: min {n.min()} max {n.max()}  ({len(n)} runs)")
    P(f"  T0 open-water scored: {len(vec(pg, T0))}")
    lr = pg[(pg.scheme == 'loo') & (pg.season == 'ow')].drop_duplicates('gauge_id')
    P(f"  LOO open-water scored by regime: {lr.regime.value_counts().to_dict()}")
    P("\n[1] Scorecard (LOO, open water; medians)")
    show = ["base", "depth", "n_ow", "nse", "kge", "lognse", "d_t0", "d_ref", "d_ref_lo", "d_ref_hi", "d_ref_ci",
            "d_ref_p", "d_ref_p_holm", "win", "tie", "loss", "verdict", "nse_sp5", "gap_loo_minus_sp5", "kge_all", "d_ref_kge_all"]
    P(sc[[c for c in show if c in sc]].round(3).to_string(index=False))
    P("\n[2] Regime medians, open water (rain = descriptive only)")
    P(sc[["base", "depth", "nse_melt", "n_melt", "nse_snow", "n_snow", "nse_rain", "n_rain"]].round(3).to_string(index=False))
    P("\n[3] Fine-tuning depth (paired over LOO gauges; gauge-bootstrap CI)")
    P(dt.round(3).to_string(index=False) if len(dt) else "  none")
    P("\n  Chosen depth per base (deeper only if p<0.05 and median>0): " + ", ".join(f"{b}={DEPTH[d]}" for b, d in pick.items()))
    P(f"\n[4] Candidates at their chosen depth vs reference h1024 · {DEPTH[ref_dep]}")
    P(cand.round(3).to_string(index=False) if len(cand) else "  none")
    P("\n[5] PROVISIONAL decision")
    if len(winners):
        P(f"  Provisional winner: {w.base} · {DEPTH[w.depth]}  (median ΔNSE {w.med:+.3f}, CI [{w.lo:+.3f}, {w.hi:+.3f}] {w.ci}, "
          f"p={w.p:.3g}, Holm p={w.p_holm:.3g}; spatial5 Δ {w.sp5:+.3f}; all-season KGE Δ {w.kge_all:+.3f})")
        others = winners.iloc[1:3]
        if len(others):
            P("  Runners-up also passing: " + ", ".join(f"{r.base} · {DEPTH[r.depth]}" for _, r in others.iterrows()))
    else:
        P(f"  No configuration beats h1024 · {DEPTH[ref_dep]} beyond the bootstrap CI with guards intact -> h1024 · {DEPTH[ref_dep]} stays.")
    P("  To LOCK (protocol s9): run seed replicates of the winner, the runners-up and h1024 at the chosen depth on the 42 LOO folds,")
    P("  and accept only if the paired difference exceeds both the WY-bootstrap CI and the across-seed spread.")
    P("  lb1460 not yet scored (job 2212851); nosoil head+LSTM incomplete (13/48).")
    P("\n[6] Gauge categories under the provisional config")
    P(pd.crosstab(cat.regime, cat.category).to_string())
    P("\n  by spatial fold:")
    P(pd.crosstab(cat.Kfold_group, cat.category).to_string())
    fe = cat[cat.fails_everywhere]
    P(f"\n  NSE<0 in EVERY configuration ({len(fe)}): " + (", ".join(f"{g} {str(r.get('station_nm', ''))[:30]} ({r.regime})" for g, r in fe.iterrows()) or "none"))
    asens = cat[cat.architecture_sensitive]
    P(f"  Architecture-sensitive, NSE range > 0.5 ({len(asens)}): " + (", ".join(f"{g} ({r.regime}, best {r.best_run})" for g, r in asens.iterrows()) or "none"))
    P("\n[7] Protocol caveats for the meeting")
    P("  * dNSE vs DOY climatology uses the gauge's own record: Tier-2 reference, not a fair Tier-1 benchmark (s7).")
    P("    The fair Tier-1 reference (regionalised Fourier) and Knoben/HydroBM are not built yet.")
    P("  * Counts here (v4 assignments: 80 evaluated / 48 OW scored / 42 LOO) supersede the v0.41 document text (75 / 44 / 37).")
    P(f"\nwrote {out}/: report.txt scorecard.csv depth_tests.csv gauge_categories.csv gate_long.csv fig1..fig6")
    txt = "\n".join(L)
    open(os.path.join(out, "report.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
