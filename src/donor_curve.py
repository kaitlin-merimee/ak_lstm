#!/usr/bin/env python
"""donor_curve.py - donor pools judged three ways, per tier (e.g. fcast_s42):
  (1) vs S0 (all donors)                 - the practical question: does selecting beat using everything?
  (2) vs the size-skill curve of ALL random controls (median NSE ~ log10 n donors)
                                         - the science question, without relying on one random draw
  (3) vs its own size-matched control    - the original pre-registered pair (kept for the supplement)
Open water, scored gauges, managed removed unless --keep-managed. Paired stats per gauge: median difference,
gauge-bootstrap 95% CI, win fraction, Wilcoxon p, Holm-adjusted p across the pools of a tier.
Then the same tests with the training seeds combined (each gauge's NSE averaged over the seeds): pools run with at least
3 seeds, against S0 and against their own size-matched controls. This is the version to quote; one seed is not enough.
Reads the donor per_gauge.csv; writes <out>/donor_curve.csv, controls_curve.csv and donor_seeds.csv.
"""
import argparse, os, re
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument("--per-gauge", default="results/eval_donor_v4/all_vs_S0/per_gauge.csv")
ap.add_argument("--managed", default="data/protocol/managed_flags_v4.csv")
ap.add_argument("--keep-managed", action="store_true")
ap.add_argument("--season", default="ow")
ap.add_argument("--n-s0", type=int, default=8823)
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--out", default="results/eval_donor_v4/summary")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(1)
norm_id = lambda s: re.sub(r"^[^0-9]*", "", str(s)).strip()


def paired(x, y):
    d = (x - y).dropna()
    if len(d) < 3:
        return dict(n=len(d), d=np.nan, lo=np.nan, hi=np.nan, win=np.nan, p=np.nan)
    meds = np.median(rng.choice(d.values, (a.n_boot, len(d)), replace=True), axis=1)
    try:
        p = wilcoxon(d.values).pvalue
    except ValueError:
        p = np.nan
    return dict(n=len(d), d=d.median(), lo=np.percentile(meds, 2.5), hi=np.percentile(meds, 97.5), win=(d > 0).mean(), p=p)


def holm(p):
    p = np.asarray(p, float); out = np.full(len(p), np.nan); ok = np.where(~np.isnan(p))[0]
    o = ok[np.argsort(p[ok])]; run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(o) - i) * p[j])); out[j] = run
    return out


pg = pd.read_csv(a.per_gauge, dtype={"gauge_id": str})
pg["gauge_id"] = pg["gauge_id"].map(norm_id)
pg = pg[(pg["season"] == a.season) & (pg["scored"].astype(str).str.lower() == "true")]
if not a.keep_managed:
    if not os.path.exists(a.managed):
        raise SystemExit(f"{a.managed} not found (use --keep-managed to skip)")
    m = pd.read_csv(a.managed, dtype=str)
    idc = next(c for c in m.columns if re.search("gauge|site|station|basin", c, re.I))
    if "action" in m.columns:
        m = m[m["action"].str.lower() == "exclude"]
    pg = pg[~pg["gauge_id"].isin(set(m[idc].map(norm_id)))]

rx = re.compile(r"^donorv4_([a-z]+_s\d+)_(.+)_\d{4}_\d{6}$")
pg = pg[pg["run"].str.match(rx)].copy()
pg["tier"] = pg["run"].str.replace(rx, r"\1", regex=True)
pg["arm"] = pg["run"].str.replace(rx, r"\2", regex=True)
dup = pg.groupby(["tier", "arm"])["run"].nunique()
if (dup > 1).any():
    raise SystemExit(f"more than one run dir for: {dup[dup > 1].index.tolist()} - archive the extras first")

rows, crows, wide = [], [], {}
pd.set_option("display.width", 250)
for tier, d in pg.groupby("tier"):
    w = d.pivot(index="gauge_id", columns="arm", values="nse")
    wide[tier] = w
    ctrl = {}
    for c in w.columns:
        mm = re.match(r"^X_rand_n(\d+)_for_(.+)$", c)
        if mm:
            ctrl[mm.group(2)] = (c, int(mm.group(1)))
    xs = np.log10([n for _, n in ctrl.values()]); ys = np.array([w[c].median() for c, _ in ctrl.values()])
    fit = len(ctrl) >= 4
    if fit:
        b, a0 = np.polyfit(xs, ys, 1); sd = (ys - (a0 + b * xs)).std(ddof=2)
        for (pool, (c, n)), y in zip(ctrl.items(), ys):
            crows.append(dict(tier=tier, control=c, n_donors=n, nse=y, curve=a0 + b * np.log10(n), resid=y - (a0 + b * np.log10(n))))
    print(f"\n===== {tier}: {w.shape[0]} gauges, {len(ctrl)} controls" +
          (f"; controls: NSE = {a0:.3f} + {b:.3f} log10(n), scatter SD {sd:.3f}" if fit else "; too few controls for a curve") + " =====")
    if "S0_global_all" in w and fit:
        print(f"S0 (n={a.n_s0}): median {w['S0_global_all'].median():.3f}; random-donor curve at that size {a0 + b*np.log10(a.n_s0):.3f}")
    tr = []
    for pool in [c for c in w.columns if not c.startswith("X_rand") and c != "S0_global_all"]:
        r = dict(tier=tier, pool=pool, n_donors=ctrl[pool][1] if pool in ctrl else np.nan, nse=w[pool].median())
        if "S0_global_all" in w:
            r.update({f"S0_{k}": v for k, v in paired(w[pool], w["S0_global_all"]).items()})
        if pool in ctrl:
            r.update({f"ctl_{k}": v for k, v in paired(w[pool], w[ctrl[pool][0]]).items()})
            if fit:
                cv = a0 + b * np.log10(ctrl[pool][1])
                r.update(curve=cv, vs_curve=r["nse"] - cv, vs_curve_sd=(r["nse"] - cv) / sd)
        tr.append(r)
    if not tr:
        print("only S0 here, nothing to compare"); continue
    t = pd.DataFrame(tr)
    for k in ("S0_p", "ctl_p"):
        if k in t:
            t[k + "_holm"] = holm(t[k].values)
    rows.append(t)
    cols = [c for c in ["pool", "n_donors", "nse", "S0_d", "S0_lo", "S0_hi", "S0_win", "S0_p_holm", "vs_curve", "vs_curve_sd",
                        "ctl_d", "ctl_p_holm"] if c in t]
    print(t[cols].sort_values("nse", ascending=False).round(3).to_string(index=False))
pd.concat(rows).to_csv(os.path.join(a.out, "donor_curve.csv"), index=False)
pd.DataFrame(crows).to_csv(os.path.join(a.out, "controls_curve.csv"), index=False)

# seeds combined
srows = []
for inp in sorted({t.rsplit("_s", 1)[0] for t in wide}):
    W = {t.rsplit("_s", 1)[1]: w for t, w in wide.items() if t.rsplit("_s", 1)[0] == inp}

    def mean_over(arm, seeds):
        """NSE per gauge averaged over the seeds; a gauge missing in any seed is left out."""
        return pd.concat([W[s][arm] for s in seeds], axis=1).mean(axis=1, skipna=False)

    arms = sorted({c for w in W.values() for c in w if not c.startswith("X_rand") and c != "S0_global_all"})
    tr = []
    for pool in arms:
        seeds = sorted(s for s, w in W.items() if pool in w and "S0_global_all" in w)
        if len(seeds) < 3:
            continue
        x, y = mean_over(pool, seeds), mean_over("S0_global_all", seeds)
        r = dict(inputs=inp, pool=pool, seeds=len(seeds), nse=x.median(), S0_nse=y.median(),
                 per_seed=" ".join(f"{W[s][pool].median():.2f}" for s in seeds), S0_per_seed=" ".join(f"{W[s]['S0_global_all'].median():.2f}" for s in seeds))
        r.update({f"S0_{k}": v for k, v in paired(x, y).items()})
        r["seeds_above_S0"] = sum((W[s][pool] - W[s]["S0_global_all"]).median() > 0 for s in seeds)
        c = {s: next((k for k in W[s] if re.match(rf"^X_rand_n\d+_for_{re.escape(pool)}$", k)), None) for s in seeds}
        if all(c.values()):
            z = pd.concat([W[s][c[s]] for s in seeds], axis=1).mean(axis=1, skipna=False)
            r["ctl_nse"] = z.median(); r.update({f"ctl_{k}": v for k, v in paired(x, z).items()})
        tr.append(r)
    if not tr:
        print(f"\n===== {inp}: no pool has 3 seeds yet ====="); continue
    t = pd.DataFrame(tr)
    for k in ("S0_p", "ctl_p"):
        if k in t:
            t[k + "_holm"] = holm(t[k].values)
    srows.append(t)
    print(f"\n===== {inp}, SEEDS COMBINED: S0 per seed {t.S0_per_seed[0]}, median of seed-averaged NSE {t.S0_nse[0]:.3f} =====")
    print(t[[c for c in ["pool", "seeds", "per_seed", "nse", "S0_d", "S0_lo", "S0_hi", "S0_win", "S0_p_holm", "seeds_above_S0", "ctl_nse", "ctl_d", "ctl_lo", "ctl_hi",
                         "ctl_p_holm"] if c in t]].sort_values("nse", ascending=False).round(3).to_string(index=False))
if srows:
    pd.concat(srows).to_csv(os.path.join(a.out, "donor_seeds.csv"), index=False)
print(f"\nwrote {a.out}/donor_curve.csv, controls_curve.csv" + (" and donor_seeds.csv" if srows else ""))