#!/usr/bin/env python
"""gate_strata.py -- gate results with managed gauges removed, the regionalised Fourier
benchmark as the Tier-1 reference (protocol s7), and stratification by basin traits.

Reads (no rescoring):
  results/eval_gate_v4/loo_vs_fourier/per_gauge.csv   (all LOO runs + T0 + Fourier runs)
  data/protocol/basin_assignments_v4.csv               (area, delineation, regime)
  data/attributes_v4/attributes_hydroatlas_akmaritime_eval_v1.csv
  data/protocol/managed_flags_v4.csv                   (action = exclude -> removed)
Writes results/eval_gate_v4/strata/: strata.txt, *.csv, figA/B/C PNGs.

Pre-registered strata (fixed before looking): log area, delineation source, |area mismatch|,
glacier %, mean precipitation, mean elevation, urban %, T0 skill. Spearman rho with Holm
correction; no other attributes are tested.
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, wilcoxon, mannwhitneyu

T0 = "bench_c3_h1024_wd1e5_nse_v3_2609_003427"
FOUR = "bench_fourier_ridge_loo"
FOUR_KNN = "bench_fourier_knn_loo"
FOUR_IN = "bench_fourier_insample"
REF = "ft_t2_h1024_loo"
CAND = "ft_t2_statics_embed_loo"
INK, MUTED, GRID = "#222222", "#6b6b66", "#e4e3de"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9993"
rng = np.random.default_rng(7)
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})

LABEL = {FOUR: "Fourier, regionalised (Tier 1 reference)", FOUR_KNN: "Fourier, kNN (check)",
         T0: "T0 zero-shot (h1024)", REF: "h1024 · head+LSTM", CAND: "statics_embed · head+LSTM",
         FOUR_IN: "Fourier, own record (Tier 2 reference)"}


def boot_med(x, n=4000):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 3:
        return np.nan, np.nan
    m = np.median(x[rng.integers(0, len(x), (n, len(x)))], axis=1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o])
    out = np.empty(m)
    out[o] = np.minimum(adj, 1)
    return out


def short(run):
    if run in LABEL:
        return LABEL[run]
    b = run.replace("ft_", "").replace("_loo", "")
    d, base = b.split("_", 1)
    return f"{base} · " + {"t1": "head", "t2": "head+LSTM", "t3": "head+LSTM+embed"}[d]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-gauge", default="results/eval_gate_v4/loo_vs_fourier/per_gauge.csv")
    ap.add_argument("--assign", default="data/protocol/basin_assignments_v4.csv")
    ap.add_argument("--attrs", default="data/attributes_v4/attributes_hydroatlas_akmaritime_eval_v1.csv")
    ap.add_argument("--managed", default="data/protocol/managed_flags_v4.csv")
    ap.add_argument("--out", default="results/eval_gate_v4/strata")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    pg = pd.read_csv(a.per_gauge, dtype={"gauge_id": str})
    pg["gauge_id"] = pg.gauge_id.str.replace("akmaritime_", "", regex=False)
    pg = pg[(pg.season == "ow") & pg.scored.astype(str).str.lower().isin(["true", "1", "1.0"])]
    W = pg.pivot_table(index="gauge_id", columns="run", values="nse")

    asg = pd.read_csv(a.assign, dtype=str)
    asg["gauge_id"] = asg.basin_id.str.replace("akmaritime_", "", regex=False)
    asg = asg.set_index("gauge_id")
    at = pd.read_csv(a.attrs, dtype={"site_no": str})
    at["gauge_id"] = at.site_no.str.replace("akmaritime_", "", regex=False).str.zfill(8)
    at = at.set_index("gauge_id")
    man = pd.read_csv(a.managed, dtype={"gauge_id": str}).set_index("gauge_id")
    excl = set(man[man.action == "exclude"].index)

    loo_runs = [c for c in W.columns if c.startswith("ft_") and c.endswith("_loo")]
    loo_g = W[REF].dropna().index                       # the 42 LOO held-out gauges
    keep = [g for g in loo_g if g not in excl]
    dropped = [g for g in loo_g if g in excl]

    F = pd.DataFrame(index=loo_g)
    F["regime"] = asg.reindex(loo_g).regime
    F["station"] = asg.reindex(loo_g).station_nm
    F["log10_area_km2"] = np.log10(asg.reindex(loo_g).nhm_area_km2.astype(float))
    F["usgs_ref_polygon"] = (asg.reindex(loo_g).polygon_source == "usgs_ref").astype(float)
    F["abs_area_mismatch_pct"] = asg.reindex(loo_g).pct_diff.astype(float).abs()
    for c, n in [("gla_pc_sse", "glacier_pct"), ("pre_mm_syr", "precip_mm_yr"),
                 ("ele_mt_sav", "elevation_m"), ("urb_pc_sse", "urban_pct")]:
        F[n] = pd.to_numeric(at.reindex(loo_g)[c], errors="coerce") if c in at else np.nan
    F["t0_nse"] = W[T0].reindex(loo_g)
    F["managed_excluded"] = F.index.isin(excl)
    for r in [FOUR, FOUR_KNN, FOUR_IN, T0, REF, CAND]:
        F[f"nse::{r}"] = W[r].reindex(loo_g) if r in W else np.nan
    F.to_csv(os.path.join(a.out, "gauge_table.csv"))

    L = []
    P = L.append
    P("=" * 96)
    P("Gate results: managed gauges removed, regionalised Fourier as Tier-1 reference, stratified")
    P("=" * 96)
    P(f"LOO held-out gauges: {len(loo_g)}; excluded as managed: {len(dropped)} -> analysed: {len(keep)}")
    for g in dropped:
        P(f"   - {g} {man.loc[g, 'station_nm']} [{man.loc[g, 'status']}]")
    P("   regime after exclusion: " + str(F.loc[keep, 'regime'].value_counts().to_dict()))

    # ------------------------------------------------------------- ladder vs Fourier
    P("\n[1] Same gauges, open water: median NSE and paired difference vs regionalised Fourier")
    rows = []
    order = [FOUR, FOUR_KNN, T0] + sorted(loo_runs) + [FOUR_IN]
    for r in order:
        if r not in W:
            continue
        for label, gs in [("managed removed", keep), ("all LOO gauges", list(loo_g))]:
            x = W[r].reindex(gs)
            d = (W[r] - W[FOUR]).reindex(gs).dropna()
            lo, hi = boot_med(x)
            dlo, dhi = boot_med(d)
            p = wilcoxon(d).pvalue if r != FOUR and len(d) > 5 and (d != 0).any() else np.nan
            rows.append(dict(run=r, set=label, n=x.notna().sum(), nse_med=x.median(), lo=lo, hi=hi,
                             d_fourier=d.median() if r != FOUR else np.nan, d_lo=dlo, d_hi=dhi, p=p,
                             frac_beats_fourier=(d > 0).mean() if r != FOUR else np.nan))
    lad = pd.DataFrame(rows)
    lad.to_csv(os.path.join(a.out, "vs_fourier.csv"), index=False)
    pd.set_option("display.width", 200)
    P(lad[lad.set == "managed removed"].drop(columns="set").round(3).to_string(index=False))
    P("  (gauge-bootstrap 95% CIs; the WY-bootstrap version is in loo_vs_fourier/paired_vs_baseline.csv, all gauges)")

    # ------------------------------------------------- architecture, managed removed
    P("\n[2] Architecture at head+LSTM vs h1024 head+LSTM, managed removed (paired, open water)")
    arows = []
    for r in sorted(c for c in loo_runs if c.startswith("ft_t2_") and c != REF):
        d = (W[r] - W[REF]).reindex(keep).dropna()
        lo, hi = boot_med(d)
        arows.append(dict(run=r, n=len(d), d_med=d.median(), lo=lo, hi=hi,
                          p=wilcoxon(d).pvalue if (d != 0).any() else np.nan,
                          win=(d > 0.02).sum(), tie=(d.abs() <= 0.02).sum(), loss=(d < -0.02).sum()))
    arch = pd.DataFrame(arows)
    arch["p_holm"] = holm(arch.p.fillna(1).values)
    arch = arch.sort_values("d_med", ascending=False)
    arch.to_csv(os.path.join(a.out, "architecture_managed_removed.csv"), index=False)
    P(arch.round(3).to_string(index=False))

    # ------------------------------------------------------------------- strata
    factors = [("log10_area_km2", "Basin area (log10 km²)"), ("usgs_ref_polygon", "USGS reference polygon (1) vs fabric (0)"),
               ("abs_area_mismatch_pct", "|Area mismatch| (%)"), ("glacier_pct", "Glacier (%)"),
               ("precip_mm_yr", "Mean precipitation (mm/yr)"), ("elevation_m", "Mean elevation (m)"),
               ("urban_pct", "Urban (%)"), ("t0_nse", "T0 zero-shot NSE")]
    P("\n[3] Strata (managed removed). Spearman rho; Holm-corrected within each outcome column")
    srows = []
    outcomes = [(f"nse::{REF}", "NSE h1024 head+LSTM"), (f"nse::{FOUR}", "NSE Fourier"),
                ("gain_vs_fourier", "ΔNSE h1024 head+LSTM − Fourier"), ("gain_cand", "ΔNSE statics_embed − h1024")]
    G = F.loc[keep].copy()
    G["gain_vs_fourier"] = G[f"nse::{REF}"] - G[f"nse::{FOUR}"]
    G["gain_cand"] = G[f"nse::{CAND}"] - G[f"nse::{REF}"]
    for f, flab in factors:
        for o, olab in outcomes:
            x, y = G[f], G[o]
            m = x.notna() & y.notna()
            if m.sum() < 8 or x[m].nunique() < 2:
                rho, p = np.nan, np.nan
            else:
                rho, p = spearmanr(x[m], y[m])
            srows.append(dict(factor=flab, outcome=olab, n=int(m.sum()), rho=rho, p=p))
    st = pd.DataFrame(srows)
    st["p_holm"] = np.nan
    for o in st.outcome.unique():
        mm = (st.outcome == o) & st.p.notna()
        st.loc[mm, "p_holm"] = holm(st.loc[mm, "p"].values)
    st.to_csv(os.path.join(a.out, "strata_spearman.csv"), index=False)
    P(st.pivot(index="factor", columns="outcome", values="rho").round(2).to_string())
    P("\n  Holm p:")
    P(st.pivot(index="factor", columns="outcome", values="p_holm").round(3).to_string())

    # area bins + delineation split, and the confound check
    G["area_bin"] = pd.cut(10 ** G.log10_area_km2, [0, 100, 500, 5000, 1e7], labels=["<100", "100–500", "500–5,000", ">5,000"])
    P("\n  Median NSE by basin area (managed removed):")
    P(G.groupby("area_bin", observed=False).agg(n=(f"nse::{REF}", "size"), h1024=(f"nse::{REF}", "median"),
                                                statics_embed=(f"nse::{CAND}", "median"), fourier=(f"nse::{FOUR}", "median"),
                                                t0=(f"nse::{T0}", "median")).round(2).to_string())
    P("\n  Median NSE by delineation source:")
    P(G.groupby("usgs_ref_polygon").agg(n=(f"nse::{REF}", "size"), h1024=(f"nse::{REF}", "median"),
                                        fourier=(f"nse::{FOUR}", "median"), median_area_km2=("log10_area_km2", lambda s: 10 ** s.median())).round(2).to_string())
    fab = G[G.usgs_ref_polygon == 0]
    if len(fab) > 8:
        rho, p = spearmanr(fab.log10_area_km2, fab[f"nse::{REF}"])
        P(f"\n  Confound check -- area vs NSE within fabric-polygon gauges only: rho={rho:+.2f}, p={p:.3f}, n={len(fab)}")
    small = G[10 ** G.log10_area_km2 < 300]
    if small.usgs_ref_polygon.nunique() == 2:
        x, y = small[small.usgs_ref_polygon == 1][f"nse::{REF}"], small[small.usgs_ref_polygon == 0][f"nse::{REF}"]
        P(f"  Confound check -- basins < 300 km²: USGS-ref median {x.median():.2f} (n={len(x)}) vs fabric {y.median():.2f} "
          f"(n={len(y)}), Mann-Whitney p={mannwhitneyu(x, y).pvalue:.3f}")
    P(f"\n  Urban % of the two urban gauges kept: " + ", ".join(
        f"{g} {F.loc[g, 'urban_pct']:.1f}%" for g in ["15274600", "15275100"] if g in F.index))

    # ================================================================= figures
    # A: ladder
    lm = lad[lad.set == "managed removed"].set_index("run")
    show = [r for r in [FOUR, T0, REF, CAND, FOUR_IN] if r in lm.index]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    cols = {FOUR: GRAY, T0: GRAY, REF: BLUE, CAND: ORANGE, FOUR_IN: GRAY}
    for i, r in enumerate(show):
        row = lm.loc[r]
        ax.plot([row.lo, row.hi], [i, i], color=cols[r], lw=3, solid_capstyle="round")
        ax.plot(row.nse_med, i, "o", ms=9, color=cols[r], mec=cols[r] if r == FOUR_IN else "white", mew=1.5,
                mfc="white" if r == FOUR_IN else cols[r])
        txt = f"{row.nse_med:.2f}"
        if r != FOUR and pd.notna(row.frac_beats_fourier) and r != FOUR_IN:
            txt += f"  (beats Fourier at {row.frac_beats_fourier * 100:.0f}% of gauges)"
        ax.text(max(row.hi, row.nse_med) + 0.03, i, txt, va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(show)), [LABEL[r] for r in show])
    ax.set_ylim(len(show) - 0.5, -0.5)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlim(-0.3, 1.25)
    ax.set_xticks(np.arange(-0.2, 1.01, 0.2))
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("Median NSE, open water (95% CI)")
    ax.set_title(f"How good is the fine-tuned model?  Same {len(keep)} held-out gauges, managed removed",
                 loc="left", fontsize=10.5)
    fig.text(0.01, 0.01, "Hollow = Tier-2 reference (uses the gauge's own record) — an upper bound, not a fair comparison for held-out gauges.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(a.out, "figA_vs_fourier.png"), dpi=200)
    plt.close(fig)

    # B: architecture dot plot
    fig, ax = plt.subplots(figsize=(7.4, 0.42 * len(arch) + 1.5))
    for i, (_, r) in enumerate(arch.iterrows()):
        c = ORANGE if r.lo > 0 else (GRAY if r.hi > 0 else "#e34948")
        ax.plot([r.lo, r.hi], [i, i], color=c, lw=3, solid_capstyle="round")
        ax.plot(r.d_med, i, "o", ms=8, color=c, mec="white", mew=1.5)
        ax.text(0.33, i, f"{r.d_med:+.3f}   {int(r.win)}/{int(r.tie)}/{int(r.loss)}", va="center", fontsize=8.5)
    ax.text(0.33, -0.9, "median   win/tie/loss", fontsize=7.5, color=MUTED)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(arch)), [short(r).replace(" · head+LSTM", "") for r in arch.run])
    ax.set_ylim(len(arch) - 0.5, -1.2)
    ax.set_xlim(-0.3, 0.3)
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("Paired ΔNSE vs h1024 (both fine-tuned head+LSTM), open water")
    ax.set_title(f"Which architecture?  {len(keep)} held-out gauges, managed removed", loc="left", fontsize=10.5)
    fig.text(0.01, 0.01, "Line = 95% CI (gauge bootstrap). Orange = CI above zero. Single seed: confirm with seed replicates before locking.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 0.82, 1))
    fig.savefig(os.path.join(a.out, "figB_architecture.png"), dpi=200)
    plt.close(fig)

    # C: strata -- NSE vs each factor, model filled, Fourier hollow
    cont = [f for f in factors if f[0] != "usgs_ref_polygon" and G[f[0]].notna().sum() > 5]
    ncol = 4
    nrow = int(np.ceil((len(cont) + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 3.2 * nrow), sharey=True)
    axes = axes.ravel()
    ym = lambda s: np.clip(s, -1, 1)
    for ax, (f, flab) in zip(axes, cont):
        x = ym(G[f]) if f == "t0_nse" else G[f]
        ax.scatter(x, ym(G[f"nse::{FOUR}"]), s=26, facecolor="none", edgecolor=GRAY, lw=1, label="Fourier (Tier 1 ref)")
        ax.scatter(x, ym(G[f"nse::{REF}"]), s=26, color=BLUE, lw=0, label="h1024 · head+LSTM")
        r = st[(st.factor == flab) & (st.outcome == "NSE h1024 head+LSTM")]
        if len(r) and pd.notna(r.rho.iloc[0]):
            ax.set_title(f"{flab}\nρ = {r.rho.iloc[0]:+.2f}  (Holm p = {r.p_holm.iloc[0]:.2f})", fontsize=9, loc="left")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.grid(color=GRID)
    ax = axes[len(cont)]
    for k, lab in [(0, "fabric"), (1, "USGS ref")]:
        s = G[G.usgs_ref_polygon == k]
        jx = k + rng.uniform(-0.12, 0.12, len(s))
        ax.scatter(jx + 0.18, ym(s[f"nse::{FOUR}"]), s=26, facecolor="none", edgecolor=GRAY, lw=1)
        ax.scatter(jx, ym(s[f"nse::{REF}"]), s=26, color=BLUE, lw=0)
        ax.plot([k - 0.2, k + 0.2], [s[f"nse::{REF}"].median()] * 2, color=INK, lw=2)
    ax.set_xticks([0.09, 1.09], [f"fabric (n={int((G.usgs_ref_polygon == 0).sum())})", f"USGS ref (n={int((G.usgs_ref_polygon == 1).sum())})"])
    ax.set_title("Delineation source", fontsize=9, loc="left")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.grid(color=GRID)
    for ax in axes[len(cont) + 1:]:
        ax.axis("off")
    for ax in axes[::ncol]:
        ax.set_ylabel("NSE, open water (clipped at −1)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"Where does the model struggle?  {len(keep)} held-out gauges, managed removed", x=0.01, ha="left", fontsize=11)
    fig.text(0.01, 0.005, "Filled = fine-tuned LSTM; hollow = regionalised Fourier at the same gauge. If both are low, the basin is hard (or its data are); "
             "if only the LSTM is low, the model is the problem.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(os.path.join(a.out, "figC_strata.png"), dpi=200)
    plt.close(fig)

    P(f"\nwrote {a.out}/: strata.txt gauge_table.csv vs_fourier.csv architecture_managed_removed.csv strata_spearman.csv figA-C")
    txt = "\n".join(L)
    open(os.path.join(a.out, "strata.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
