#!/usr/bin/env python
"""compare_adcp_lstm.py -- ADCP discharge vs LSTM at every field site (step 5).

Models: S0 = zero-shot global model (never saw a maritime Alaska gauge); FT = S0 fine-tuned on Alaska gauges, using the
spatial fold that HELD OUT this river system (field_basins.csv sp5_fold). Where no modelled gauge is on the river, no
fold trained on it, so the median of the five folds is used. A river split over folds gets no FT value.
Q [m3/s] = q [mm/d] * area [km2] / 86.4, area = NWIS area of record at gauges, delineated area elsewhere.
ADCP Q comes from QRev when results/qrev/qrev_results.csv has the site, otherwise the preliminary WinRiver value.
Headline sample: ADCP tier Accept or Flag, and basin verdict ok or flag. Everything is plotted; exclusions are drawn hollow.
An ADCP value is a ~10-30 min snapshot and the model is a UTC-day mean, so diurnal melt cycles add scatter.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

G2 = "/uufs/chpc.utah.edu/common/home/johnsonrc-group2"


NAMES = {"APBA2_0": "Anchor R.", "Copper Ungauged_0": "Copper R. above Klutina", "CopperUpper_Ungauged": "Copper R., upper section",
         "DeepCreek_Ungauged_0": "Deep Cr.", "GAKA2_0": "Gakona R.", "GULA2_0": "Gulkana R. (i-gauge)", "KLUA2_0": "Klutina R.",
         "KNKA2_0": "Knik R. (May)", "LSHA2_0": "Little Susitna R.", "LittleNelchina01_0": "Little Nelchina R.", "MACA2_0": "Maclaren R.",
         "NINA2_0": "Ninilchik R.", "SCNA2_0": "Salmon Cr.", "SUDA2_0": "Susitna R.", "SheepCreek_Ungauged_0": "Sheep Cr.",
         "SnowRiverBridge_0": "Snow R.", "TKTA2_0": "Talkeetna R.", "TONA2_0": "Tonsina R.", "VictorCreek_Ungauged_0": "Victor Cr.",
         "WILA2_0": "Willow Cr.", "BearCreek_Ungauged_0": "Bear Cr.", "DryStraits_Unnamed_0": "Dry Straits (unnamed)", "FLSA2_0": "Falls Cr.",
         "FishCreekDougIslnd_0": "Fish Cr., Douglas Is.", "Juneau-Cowee-Creek_0": "Cowee Cr.", "OhmerCreek_Ungauged_0": "Ohmer Cr.",
         "SumnerCreek_Ungaguged_0": "Sumner Cr.", "Ungauged_Chilkoot_0": "Chilkoot R.", "Ungauged_Porcupine_0": "Porcupine Cr.", "WCSA2_0": "West Cr.",
         "15258000_0": "Kenai R., Cooper Landing", "15266300_0": "Kenai R., Soldotna", "15281000_0": "Knik R.", "GulkanaRiver_152002280_0": "Gulkana R., Sourdough",
         "15052900-MendenhallR_0": "Mendenhall R.", "15056210_0": "Taiya R.", "15056560_0": "Klehini R."}


def stats(d, m):
    x = d[(d[m] > 0) & (d.q_adcp > 0)]
    if x.empty:
        return dict(model=m, n=0)
    r = x[m] / x.q_adcp
    lr = np.log(r)
    rng = np.random.default_rng(0)
    b = [np.median(np.abs(rng.choice(r, len(r)) - 1)) * 100 for _ in range(5000)]
    return dict(model=m, n=len(x), median_abs_err_pct=100 * np.median(np.abs(r - 1)), ci_lo=np.percentile(b, 2.5),
                ci_hi=np.percentile(b, 97.5), median_ratio=np.median(r), within_25pct=(np.abs(r - 1) <= .25).mean(),
                within_factor2=(np.abs(lr) <= np.log(2)).mean(),
                spearman_specific_q=(x[m] / x.area_km2).corr(x.q_adcp / x.area_km2, method="spearman"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--field-repo", default=f"{G2}/Meyer/ak_field2026")
    ap.add_argument("--dir", default="data/field2026")
    ap.add_argument("--sims", default="results/field2026")
    ap.add_argument("--rule", default="data/protocol/basin_polygon_rule_v1.csv")
    ap.add_argument("--out", default="results/field2026")
    a = ap.parse_args()
    FR, D, out = Path(a.field_repo), Path(a.dir), Path(a.out)
    t = pd.read_csv(FR / "results/qaqc/tiers_preliminary.csv")
    if (D / "extra_measurements.csv").exists():
        t = pd.concat([t, pd.read_csv(D / "extra_measurements.csv")[["folder", "date", "tier", "q_cms", "u95_pct"]]], ignore_index=True)
    t["q_adcp"], t["u95"], t["q_source"] = t.q_cms, t.u95_pct, "WinRiver (preliminary)"
    qf = FR / "results/qrev/qrev_results.csv"
    if qf.exists():
        q = pd.read_csv(qf); q = q[q.status.astype(str).str.startswith("ok")].set_index("folder")
        h = t.folder.isin(q.index)
        t.loc[h, "q_adcp"] = t.folder[h].map(q.q_total_mean_cms)
        t.loc[h, "u95"] = t.folder[h].map(q.qrev_u95_total_pct); t.loc[h, "q_source"] = "QRev"
    P = pd.read_csv(D / "field_points.csv")[["folder", "basin_id"]]
    B = pd.read_csv(D / "field_basins.csv")[["folder", "area_km2", "area_min_km2", "area_max_km2", "verdict", "sp5_fold"]]
    d = t.merge(P, on="folder", how="left").merge(B, on="folder", how="left")
    ru = pd.read_csv(a.rule, dtype={"site_no": str}).set_index("site_no").nwis_area_km2
    g = d.basin_id.astype(str).str.startswith("akmaritime_")
    d.loc[g, "area_km2"] = d.basin_id[g].str.split("_").str[1].map(ru)
    d.loc[g, "verdict"] = "gauge polygon"
    d.loc[g, "sp5_fold"] = ""
    for f in Path("configs/folds_v4/spatial5").glob("test_*.txt"):
        d.loc[g & d.basin_id.isin(f.read_text().split()), "sp5_fold"] = f.stem[5:]
    S = pd.concat([pd.read_parquet(f) for f in sorted(Path(a.sims).glob("*.parquet"))], ignore_index=True)
    S["date"] = pd.to_datetime(S.date)
    W = S.pivot_table(index=["gauge_id", "date"], columns="model", values="sim_mmd").sort_index()
    ft = [c for c in W if c.startswith("FT_")]
    s0 = [c for c in W if c.startswith("S0_")]
    if not s0:
        raise SystemExit("no S0_* simulations found")
    d["date"] = pd.to_datetime(d.date).dt.normalize()

    def series(r):
        if r.basin_id not in W.index.get_level_values(0):
            return None
        w = W.loc[r.basin_id] * r.area_km2 / 86.4
        k = f"FT_{r.sp5_fold}"
        nogauge = pd.isna(r.sp5_fold) or r.sp5_fold == ""
        # a river split over folds has no fine-tune that never saw it: leave FT blank rather than leak
        fts = w[k] if k in w else (w[ft].median(axis=1) if ft and nogauge else pd.Series(np.nan, w.index))
        return pd.DataFrame({"S0": w[s0].mean(axis=1), "FT": fts})
    keep = {}
    for i, r in d.iterrows():
        s = series(r)
        if s is not None and r.date in s.index:
            keep[i] = s; d.loc[i, ["S0", "FT"]] = s.loc[r.date, ["S0", "FT"]].values
    d = d.reindex(columns=[*d.columns.drop(["S0", "FT"], errors="ignore"), "S0", "FT"])
    xf = D / "exclude.txt"                         # sites you rejected after looking at the maps, one folder per line
    drop = [x.strip() for x in xf.read_text().splitlines() if x.strip()] if xf.exists() else []
    d["headline"] = ~d.folder.isin(drop) & d.tier.isin(["Accept", "Flag"]) & d.verdict.isin(["ok", "flag", "gauge polygon"]) & d.S0.notna()
    d["at_gauge"] = d.basin_id.astype(str).str.startswith("akmaritime_")
    c = ["folder", "date", "tier", "q_source", "q_adcp", "u95", "area_km2", "area_min_km2", "area_max_km2", "verdict", "sp5_fold", "S0", "FT", "at_gauge", "headline"]
    d[c].to_csv(out / "adcp_vs_lstm.csv", index=False)
    print(d[c].round(1).to_string(index=False))
    st = []
    for lab, x in [("all headline", d[d.headline]), ("ungauged only", d[d.headline & ~d.at_gauge]), ("Accept only", d[d.headline & (d.tier == "Accept")])]:
        st += [dict(sample=lab, **stats(x, m)) for m in ("S0", "FT")]
    st = pd.DataFrame(st); st.to_csv(out / "adcp_vs_lstm_stats.csv", index=False)
    print("\n" + st.round(2).to_string(index=False))
    print("no simulation (no basin yet):", d[d.S0.isna()].folder.tolist())

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    C = {"S0": "#2a6f97", "FT": "#c4561d"}; N = {"S0": "zero-shot", "FT": "fine-tuned, river held out"}
    x = d[d.S0.notna()]
    fig, axs = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)
    v = np.concatenate([x.q_adcp, x.S0, x.FT.dropna()]); v = v[v > 0]; lim = [v.min() / 1.6, v.max() * 1.6]
    for ax, m in zip(axs, ("S0", "FT")):
        L = np.array(lim)
        ax.fill_between(L, L / 2, L * 2, color="0.93", lw=0); ax.plot(L, L, color="0.5", lw=1)
        for h, y in x.groupby("headline"):
            ax.errorbar(y.q_adcp, y[m], xerr=np.minimum(y.q_adcp * y.u95.fillna(0) / 100, y.q_adcp * .95), fmt="none", ecolor=C[m], alpha=.4, lw=1)
            ax.scatter(y.q_adcp, y[m], s=34, c=C[m] if h else "none", edgecolors=C[m], label="used in statistics" if h else "excluded (tier or basin)")
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="ADCP discharge (m³/s)", title=N[m]); ax.set_aspect("equal")
    axs[0].set_ylabel("LSTM discharge (m³/s)"); axs[1].legend(frameon=False, loc="upper left")
    for ax, m in zip(axs, ("S0", "FT")):
        for _, y in x[x.headline & ~x.at_gauge & x[m].notna()].iterrows():
            if abs(np.log(y[m] / y.q_adcp)) > np.log(2):
                ax.annotate(NAMES.get(y.folder, y.folder), (y.q_adcp, y[m]), xytext=(5, 3), textcoords="offset points", fontsize=7, color="0.3")
        g = x[x.at_gauge]; ax.scatter(g.q_adcp, g[m], s=80, facecolors="none", edgecolors="k", lw=.8, label="at a USGS gauge")
    axs[0].text(.97, .04, "grey band: factor of 2", transform=axs[0].transAxes, ha="right", color="0.4")
    fig.tight_layout(); fig.savefig(out / "adcp_vs_lstm_scatter.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    ung = [i for i in keep if not d.at_gauge[i] and d.headline[i]]
    for tag, ids in (("ungauged", ung), ("all", list(keep))):
        n = len(ids)
        if not n:
            continue
        fig, axs = plt.subplots(int(np.ceil(n / 4)), 4, figsize=(15, 2.7 * np.ceil(n / 4)), squeeze=False)
        for ax in axs.flat[n:]:
            ax.set_visible(False)
        for ax, i in zip(axs.flat, ids):
            r = d.loc[i]; s = keep[i]; s = s[(s.index >= r.date - pd.Timedelta(days=75)) & (s.index <= r.date + pd.Timedelta(days=45))]
            for m in ("S0", "FT"):
                ax.plot(s.index, s[m], color=C[m], lw=1.4, label=N[m])
            ax.errorbar(r.date, r.q_adcp, yerr=r.q_adcp * (r.u95 if pd.notna(r.u95) else 0) / 100, fmt="o", color="k", ms=5, capsize=2, label="ADCP")
            ax.set_title(f"{NAMES.get(r.folder, r.folder)}, {r.area_km2:,.0f} km²" + ("" if tag == "ungauged" else f"\n{r.tier}; basin {r.verdict}"), fontsize=9); ax.set_ylim(0); ax.tick_params(labelsize=7)
            ax.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator()); ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b"))
        for ax in axs[:, 0]:
            ax.set_ylabel("m³/s")
        hd, lb = axs[0, 0].get_legend_handles_labels()
        fig.legend(hd, lb, loc="upper center", ncol=3, frameon=False); fig.tight_layout(rect=(0, 0, 1, 1 - .35 / fig.get_figheight()))
        src = sorted(d.q_source[ids].unique()); fig.text(.99, .002, f"PRELIMINARY. ADCP: {' and '.join(src)}. Summer 2026.", ha="right", fontsize=8, color="0.4")
        fig.savefig(out / f"adcp_vs_lstm_hydrographs_{tag}.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    main()
