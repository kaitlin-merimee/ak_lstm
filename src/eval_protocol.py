#!/usr/bin/env python
"""eval_protocol.py -- score any run against Common Evaluation Protocol v0.4.

Consumes the common results schema (section 12), so UU, UCalgary and APRFC
output -- and benchmarks -- are scored by identical code:
    observations.{parquet,csv.gz}   gauge_id, date, obs
    <run>.{parquet,csv.gz}          gauge_id, date, sim
    basin_assignments_v3b.csv       one row per candidate gauge (Methods 2.6)
Produce these from NeuralHydrology pickles with nh_to_common.py.

What it implements (protocol section in brackets)
  * scoring window WY2011-2024; >=365 observed days per gauge, counted
    separately for open-water (Apr-Oct, primary) and all-season  [2, 4]
  * NSE, KGE + r/alpha/beta, PBIAS, NSE on log flows, dNSE vs day-of-year
    climatology, and Walters-style normalised nNSE/nKGE/nPBIAS        [2, 9]
  * summaries overall / by regime / by spatial fold, with n reported  [4, 5.2]
  * stationary bootstrap of whole water years (one shared resample per
    replicate across all gauges and runs, so cross-gauge storm correlation
    is kept) -> CIs on group medians and on paired differences vs a
    --baseline run                                                     [9]
  * daily high-flow exceedance POD / FAR / CSI                          [8]
  * optional per-event peak / timing / volume scoring (--events)         [8]
  * consistency check of computed scored-gauge flags against the
    assignment table

Hydrofabric-dependent content enters ONLY through the assignment CSV. When
the fabric reference changes, regenerate that file; this script is unchanged.

Reference for dNSE (--clim): 'loyo' = leave-one-water-year-out DOY mean of the
gauge's own scoring-window obs (default; removes the self-inclusion advantage);
'insample' = plain DOY mean. Either way it is a Tier-2-style reference (uses the
gauge's own record), so dNSE is NOT a fair Tier 0/1 benchmark -- feed a
regionalised Fourier run as a normal predictions file for that, and pass it as
--reference NAME to replace the climatology.

Example
  python src/eval_protocol.py --data results/common --assign data/protocol/basin_assignments_v3b.csv \\
      --runs bench_c3_h1024_wd1e5_nse_v3_2609_003427 abl_c3_statics_embed_2809_021525 \\
      --baseline bench_c3_h1024_wd1e5_nse_v3_2609_003427 --out results/eval_t0 --n-boot 500
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps

WINDOW = ("2010-10-01", "2024-09-30")
OW_MONTHS = (4, 5, 6, 7, 8, 9, 10)
ID_CANDIDATES = ["usgs_site_no", "gauge_id", "site_no", "basin_id"]
REGIME_NUM = {1: "rain", 2: "snow", 3: "melt"}
METRICS = ["nse", "kge", "r", "alpha", "beta", "pbias", "lognse", "dnse", "nnse", "nkge", "npbias"]


# ---------------------------------------------------------------- io
def read_table(base):
    for ext, fn in ((".parquet", pd.read_parquet), (".csv.gz", pd.read_csv), (".csv", pd.read_csv)):
        if os.path.exists(base + ext):
            df = fn(base + ext)
            df["gauge_id"] = df["gauge_id"].astype(str)
            df["date"] = pd.to_datetime(df["date"])
            return df
    sys.exit(f"cannot find {base}.parquet / .csv.gz / .csv")


def truthy(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y", "t"])


def load_assignments(path, status_col, status_val):
    a = pd.read_csv(path, dtype=str)
    idc = next((c for c in ID_CANDIDATES if c in a.columns), None)
    if idc is None:
        sys.exit(f"assignment file has none of {ID_CANDIDATES}; columns: {list(a.columns)}")
    a = a.rename(columns={idc: "gauge_id"})
    a["gauge_id"] = a["gauge_id"].str.strip()
    if status_col in a.columns and (a[status_col].str.lower() == status_val.lower()).any():
        a["in_eval"] = a[status_col].str.lower() == status_val.lower()
    else:
        print(f"[warn] {status_col}=={status_val} not found; treating rows without an exclusion_reason as evaluated")
        a["in_eval"] = a.get("exclusion_reason", pd.Series("", index=a.index)).fillna("").eq("")
    reg = a["regime"] if "regime" in a.columns else pd.Series("unknown", index=a.index)
    a["regime"] = reg.map(lambda v: REGIME_NUM.get(int(v), v) if str(v).isdigit() else str(v).lower())
    a["ft_ok"] = truthy(a["ft_train_eligible"]) if "ft_train_eligible" in a.columns else False
    return a


# ---------------------------------------------------------------- metrics
def basic(o, s, eps_frac=0.01):
    """o, s: equal-length finite arrays. Returns dict of the section-2 metrics (no dnse)."""
    out = dict.fromkeys(METRICS, np.nan)
    if len(o) < 2:
        return out
    mo, ms = o.mean(), s.mean()
    den = ((o - mo) ** 2).sum()
    if den > 0:
        out["nse"] = 1 - ((s - o) ** 2).sum() / den
    if o.std() > 0 and s.std() > 0:
        out["r"] = np.corrcoef(o, s)[0, 1]
    if o.std() > 0:
        out["alpha"] = s.std() / o.std()
    if mo != 0:
        out["beta"] = ms / mo
        out["pbias"] = 100 * (s - o).sum() / o.sum()
        eps = eps_frac * mo
        lo, ls = np.log(o + eps), np.log(np.clip(s, 0, None) + eps)
        d = ((lo - lo.mean()) ** 2).sum()
        if d > 0:
            out["lognse"] = 1 - ((ls - lo) ** 2).sum() / d
    if np.isfinite(out["r"]) and np.isfinite(out["alpha"]) and np.isfinite(out["beta"]):
        out["kge"] = 1 - np.sqrt((out["r"] - 1) ** 2 + (out["alpha"] - 1) ** 2 + (out["beta"] - 1) ** 2)
    if np.isfinite(out["nse"]):
        out["nnse"] = 1 / (2 - out["nse"])
    if np.isfinite(out["kge"]):
        out["nkge"] = 1 / (2 - out["kge"])
    if np.isfinite(out["pbias"]):
        out["npbias"] = 1 - abs(out["pbias"]) / 100
    return out


def nse_only(o, s):
    den = ((o - o.mean()) ** 2).sum()
    return 1 - ((s - o) ** 2).sum() / den if len(o) > 1 and den > 0 else np.nan


def kge_only(o, s):
    if len(o) < 2 or o.std() == 0 or s.std() == 0 or o.mean() == 0:
        return np.nan
    r = np.corrcoef(o, s)[0, 1]
    return 1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)


def water_year(dates):
    idx = pd.DatetimeIndex(dates)
    return np.asarray(idx.year + (idx.month >= 10).astype(int))


def doy_key(idx):
    k = idx.month * 100 + idx.day
    return np.where(k == 229, 228, k)


def climatology(obs_g, mode):
    """DOY climatology of one gauge's scoring-window obs, indexed by date."""
    o = obs_g.set_index("date")["obs"].dropna()
    key = pd.Series(doy_key(o.index), index=o.index)
    S = o.groupby(key).transform("sum")
    N = o.groupby(key).transform("count")
    if mode == "insample":
        return (S / N).rename("ref")
    return ((S - o) / (N - 1)).where(N > 1).rename("ref")  # one obs per (key, WY): drops own year


# ---------------------------------------------------------------- scoring
def score_run(run, sim, obs_by_g, ref_by_g, gauges, season, min_days, hf_q):
    rows, cache = [], {}
    smap = {g: d for g, d in sim.groupby("gauge_id")}
    for g in gauges:
        if g not in obs_by_g or g not in smap:
            continue
        pair = obs_by_g[g].merge(smap[g][["date", "sim"]], on="date", how="inner").dropna(subset=["obs", "sim"])
        pair = pair.join(ref_by_g[g], on="date")
        if season == "ow":
            pair = pair[pair["date"].dt.month.isin(OW_MONTHS)]
        n = len(pair)
        row = dict(run=run, gauge_id=g, season=season, n_days=n, scored=n >= min_days)
        if row["scored"]:
            o, s = pair["obs"].to_numpy(float), pair["sim"].to_numpy(float)
            row.update(basic(o, s))
            rp = pair.dropna(subset=["ref"])
            if len(rp) >= min_days:
                row["dnse"] = nse_only(rp["obs"].to_numpy(float), rp["sim"].to_numpy(float)) - \
                              nse_only(rp["obs"].to_numpy(float), rp["ref"].to_numpy(float))
            if season == "all":  # daily exceedance of the gauge's own q-quantile
                thr = np.quantile(o, hf_q)
                ho, hs = o >= thr, s >= thr
                hit, miss, fa = (ho & hs).sum(), (ho & ~hs).sum(), (~ho & hs).sum()
                row.update(hf_pod=hit / max(hit + miss, 1), hf_far=fa / max(hit + fa, 1),
                           hf_csi=hit / max(hit + miss + fa, 1))
            cache[g] = {wy: (d["obs"].to_numpy(float), d["sim"].to_numpy(float), d["ref"].to_numpy(float))
                        for wy, d in pair.assign(wy=water_year(pair["date"])).groupby("wy")}
        rows.append(row)
    return pd.DataFrame(rows), cache


def sb_index(n, mean_block, rng):
    idx = np.empty(n, int)
    idx[0] = rng.integers(n)
    for i in range(1, n):
        idx[i] = rng.integers(n) if rng.random() < 1 / mean_block else (idx[i - 1] + 1) % n
    return idx


def bootstrap(caches, n_boot, mean_block, seed):
    """caches[run][gauge] = {wy: (o, s, ref)}.  Returns {run: {gauge: (B, 3) nse/kge/dnse}}."""
    wys = sorted({wy for c in caches.values() for g in c.values() for wy in g})
    rng = np.random.default_rng(seed)
    seqs = [[wys[i] for i in sb_index(len(wys), mean_block, rng)] for _ in range(n_boot)]
    res = {r: {g: np.full((n_boot, 3), np.nan) for g in c} for r, c in caches.items()}
    for b, seq in enumerate(seqs):
        for r, c in caches.items():
            for g, byw in c.items():
                parts = [byw[w] for w in seq if w in byw]
                if not parts:
                    continue
                o = np.concatenate([p[0] for p in parts]); s = np.concatenate([p[1] for p in parts])
                ref = np.concatenate([p[2] for p in parts])
                ok = np.isfinite(ref)
                n_ = nse_only(o, s)
                res[r][g][b] = (n_, kge_only(o, s),
                                n_ - nse_only(o[ok], ref[ok]) if ok.sum() > 1 else np.nan)
    return res


def ci(x):
    x = x[np.isfinite(x)]
    return (np.percentile(x, 2.5), np.percentile(x, 97.5)) if len(x) > 20 else (np.nan, np.nan)


# ---------------------------------------------------------------- events
def score_events(events, preds, obs_all, runs):
    rows = []
    for run in runs:
        sim = preds[run]
        for _, e in events.iterrows():
            g, t0, t1 = str(e["gauge_id"]), pd.Timestamp(e["start"]), pd.Timestamp(e["end"])
            o = obs_all[(obs_all["gauge_id"] == g) & obs_all["date"].between(t0, t1)]
            s = sim[(sim["gauge_id"] == g) & sim["date"].between(t0, t1)]
            p = o.merge(s, on=["gauge_id", "date"]).dropna()
            r = dict(run=run, event=e["event"], gauge_id=g, n_days=len(p))
            if len(p) >= 2:
                io, is_ = p["obs"].idxmax(), p["sim"].idxmax()
                r.update(peak_obs=p.loc[io, "obs"], peak_sim=p.loc[is_, "sim"],
                         peak_err_pct=100 * (p.loc[is_, "sim"] / p.loc[io, "obs"] - 1),
                         timing_err_days=(p.loc[is_, "date"] - p.loc[io, "date"]).days,
                         volume_err_pct=100 * (p["sim"].sum() / p["obs"].sum() - 1))
            else:
                r["note"] = "no overlapping obs/sim (outside window or no record)"
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dir holding observations + run predictions")
    ap.add_argument("--assign", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="prediction files (name without extension)")
    ap.add_argument("--baseline", default=None, help="run for paired differences")
    ap.add_argument("--reference", default=None, help="run used instead of DOY climatology for dNSE")
    ap.add_argument("--subset", choices=["eval", "ft"], default="eval",
                    help="eval = evaluated gauges; ft = evaluated AND fine-tuning-eligible")
    ap.add_argument("--clim", choices=["loyo", "insample"], default="loyo")
    ap.add_argument("--min-days", type=int, default=365)
    ap.add_argument("--hf-quantile", type=float, default=0.99)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--block-years", type=float, default=2.0, help="mean block length, water years")
    ap.add_argument("--boot-season", choices=["ow", "all"], default="ow")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--events", default=None, help="csv: event,gauge_id,start,end")
    ap.add_argument("--status-col", default="eval_status")
    ap.add_argument("--status-val", default="evaluated")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    assign = load_assignments(a.assign, a.status_col, a.status_val)
    sel = assign[assign["in_eval"] & (assign["ft_ok"] if a.subset == "ft" else True)]
    gauges = sel["gauge_id"].tolist()
    print(f"subset={a.subset}: {len(gauges)} gauges (assignment: {len(assign)} rows)")

    obs = read_table(os.path.join(a.data, "observations"))
    obs = obs[obs["date"].between(*WINDOW)].dropna(subset=["obs"])
    obs_by_g = {g: d[["date", "obs"]].reset_index(drop=True) for g, d in obs.groupby("gauge_id")}
    preds_full = {r: read_table(os.path.join(a.data, r)) for r in a.runs + ([a.reference] if a.reference else [])}
    preds = {r: d[d["date"].between(*WINDOW)] for r, d in preds_full.items()}

    if a.reference:
        ref_by_g = {g: d.set_index("date")["sim"].rename("ref") for g, d in preds[a.reference].groupby("gauge_id")}
    else:
        ref_by_g = {g: climatology(d, a.clim) for g, d in obs_by_g.items()}
    for g in gauges:
        ref_by_g.setdefault(g, pd.Series(dtype=float, name="ref"))

    tabs, caches = [], {}
    for run in a.runs:
        for season in ("ow", "all"):
            t, c = score_run(run, preds[run], obs_by_g, ref_by_g, gauges, season, a.min_days, a.hf_quantile)
            tabs.append(t)
            if season == a.boot_season:
                caches[run] = c
    pg = pd.concat(tabs, ignore_index=True).merge(
        sel[["gauge_id", "regime"] + [c for c in ("subregime", "Kfold_group", "river_system") if c in sel.columns]],
        on="gauge_id", how="left")
    pg.to_csv(os.path.join(a.out, "per_gauge.csv"), index=False)

    # -- check computed 'scored' flags against the assignment table
    lines = []
    for season, col in (("ow", "scored_ow"), ("all", "scored_all")):
        if col in assign.columns:
            mine = pg[(pg["run"] == a.runs[0]) & (pg["season"] == season)].set_index("gauge_id")["scored"]
            theirs = truthy(assign.set_index("gauge_id")[col]).reindex(mine.index)
            bad = mine.index[mine.to_numpy() != theirs.to_numpy()].tolist()
            lines.append(f"{col}: computed {int(mine.sum())} vs table {int(theirs.sum())}; mismatches {bad or 'none'}")
    lines.append("missing predictions per run: " + "; ".join(
        f"{r}: {len(set(gauges) - set(preds[r]['gauge_id']))}" for r in a.runs))
    open(os.path.join(a.out, "checks.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # -- summaries
    groups = [("all", pg)] + [(f"regime={k}", d) for k, d in pg.groupby("regime")]
    if "Kfold_group" in pg.columns:
        groups += [(f"fold={k}", d) for k, d in pg.groupby("Kfold_group")]
    srows = []
    for run in a.runs:
        for season in ("ow", "all"):
            for name, d in groups:
                d = d[(d["run"] == run) & (d["season"] == season) & d["scored"]]
                r = dict(run=run, season=season, group=name, n_scored=len(d))
                if len(d):
                    for m in METRICS:
                        r[f"{m}_med"] = d[m].median()
                    r["nse_q25"], r["nse_q75"] = d["nse"].quantile(.25), d["nse"].quantile(.75)
                    r["frac_nse_pos"] = (d["nse"] > 0).mean()
                    r["frac_beats_ref"] = (d["dnse"].dropna() > 0).mean() if d["dnse"].notna().any() else np.nan
                    if season == "all" and "hf_pod" in d:
                        r["hf_pod_med"], r["hf_far_med"], r["hf_csi_med"] = (d[c].median() for c in ("hf_pod", "hf_far", "hf_csi"))
                srows.append(r)
    summ = pd.DataFrame(srows)

    # -- bootstrap (primary season only)
    if a.n_boot > 0:
        print(f"bootstrap: {a.n_boot} replicates over water years ...")
        res = bootstrap(caches, a.n_boot, a.block_years, a.seed)
        brows, drows = [], []
        for run in a.runs:
            for name, d in groups:
                gs = d[(d["run"] == run) & (d["season"] == a.boot_season) & d["scored"]]["gauge_id"].tolist()
                gs = [g for g in gs if g in res[run]]
                if not gs:
                    continue
                med = np.nanmedian(np.stack([res[run][g] for g in gs]), axis=0)
                for j, m in enumerate(("nse", "kge", "dnse")):
                    lo, hi = ci(med[:, j])
                    brows.append(dict(run=run, season=a.boot_season, group=name, metric=m, n=len(gs), ci_lo=lo, ci_hi=hi))
        bs = pd.DataFrame(brows)
        bs.to_csv(os.path.join(a.out, "bootstrap_medians.csv"), index=False)
        if a.baseline:
            for run in [r for r in a.runs if r != a.baseline]:
                for name, d in groups:
                    ok = lambda r_: set(d[(d["run"] == r_) & (d["season"] == a.boot_season) & d["scored"]]["gauge_id"])
                    gs = sorted(ok(run) & ok(a.baseline) & set(res[run]) & set(res[a.baseline]))
                    if not gs:
                        continue
                    obs_pt = pg[(pg["season"] == a.boot_season) & pg["gauge_id"].isin(gs)]
                    pa = obs_pt[obs_pt["run"] == run].set_index("gauge_id")
                    pb = obs_pt[obs_pt["run"] == a.baseline].set_index("gauge_id")
                    for j, m in enumerate(("nse", "kge", "dnse")):
                        dif = np.nanmedian(np.stack([res[run][g][:, j] - res[a.baseline][g][:, j] for g in gs]), axis=0)
                        x = (pa[m] - pb[m]).reindex(gs).dropna()
                        p = sps.wilcoxon(x).pvalue if len(x) >= 6 and (x != 0).any() else np.nan
                        lo, hi = ci(dif)
                        drows.append(dict(run=run, baseline=a.baseline, group=name, metric=m, n_paired=len(x),
                                          median_diff=x.median(), ci_lo=lo, ci_hi=hi, wilcoxon_p=p,
                                          ci_excludes_zero=bool(np.isfinite(lo) and (lo > 0 or hi < 0))))
            pd.DataFrame(drows).to_csv(os.path.join(a.out, "paired_vs_baseline.csv"), index=False)
        summ = summ.merge(bs.pivot_table(index=["run", "season", "group"], columns="metric", values=["ci_lo", "ci_hi"])
                          .pipe(lambda t: t.set_axis([f"{m}_{s}_boot" for s, m in t.columns], axis=1)).reset_index(),
                          on=["run", "season", "group"], how="left")
    summ.to_csv(os.path.join(a.out, "summary.csv"), index=False)

    if a.events:
        ev = score_events(pd.read_csv(a.events, dtype={"gauge_id": str}), preds_full, read_table(os.path.join(a.data, "observations")), a.runs)
        ev.to_csv(os.path.join(a.out, "events.csv"), index=False)

    if a.plots:
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
            for run in a.runs:
                d = pg[(pg["run"] == run) & (pg["season"] == a.boot_season) & pg["scored"]]
                for k, m in enumerate(("nnse", "nkge", "npbias")):
                    v = np.sort(d[m].dropna().to_numpy())
                    ax[k].step(v, np.arange(1, len(v) + 1) / max(len(v), 1), where="post", label=run[:34])
                    ax[k].set_xlabel(m); ax[k].set_ylabel("cumulative fraction of gauges")
            ax[0].legend(fontsize=6); fig.tight_layout()
            fig.savefig(os.path.join(a.out, "normalised_cdfs.png"), dpi=200)
        except Exception as e:
            print(f"[warn] plot skipped: {e}")

    show = summ[(summ["season"] == "ow") & (summ["group"] == "all")][["run", "n_scored", "nse_med", "kge_med", "beta_med", "dnse_med"]]
    print("\nOpen-water, all scored gauges:\n" + show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nwrote {a.out}/ : per_gauge.csv summary.csv checks.txt" + (" bootstrap_medians.csv" if a.n_boot else ""))


if __name__ == "__main__":
    main()
