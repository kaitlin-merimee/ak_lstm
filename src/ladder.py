#!/usr/bin/env python
"""ladder.py - same-gauge comparison of several runs ("rungs"), e.g. zero-shot -> spatial5 -> LOO -> ceiling.

Each --rung is LABEL=REGEX; the regex must match exactly one run name in the per_gauge.csv files.
Gauges are restricted to those scored in EVERY rung (managed removed unless --keep-managed), so the
medians and the paired steps between consecutive rungs are on identical gauges. Runs per season label.
Writes <out>/ladder.csv (medians) and ladder_steps.csv (paired differences between consecutive rungs).
"""
import argparse, glob, os, re
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument("--rung", action="append", required=True, help="LABEL=REGEX, in ladder order; repeat")
ap.add_argument("--glob", nargs="+", default=["results/eval_gate_v4/*/per_gauge.csv",
                                              "results/eval_donor_v4/all_vs_S0/per_gauge.csv"])
ap.add_argument("--skip", default="_pre_nov02")
ap.add_argument("--managed", default="data/protocol/managed_flags_v4.csv")
ap.add_argument("--keep-managed", action="store_true")
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--out", default="results/ladder")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(1)
norm_id = lambda s: re.sub(r"^[^0-9]*", "", str(s)).strip()

files = sorted(f for g in a.glob for f in glob.glob(g) if not re.search(a.skip, f))
if not files:
    raise SystemExit("no per_gauge.csv matched")
pg = pd.concat([pd.read_csv(f, dtype={"gauge_id": str}) for f in files], ignore_index=True)
pg["gauge_id"] = pg["gauge_id"].map(norm_id)
pg = pg[pg["scored"].astype(str).str.lower() == "true"].drop_duplicates(["run", "gauge_id", "season"])
if not a.keep_managed:
    if not os.path.exists(a.managed):
        raise SystemExit(f"{a.managed} not found (use --keep-managed to skip)")
    m = pd.read_csv(a.managed, dtype=str)
    idc = next(c for c in m.columns if re.search("gauge|site|station|basin", c, re.I))
    if "action" in m.columns:
        m = m[m["action"].str.lower() == "exclude"]
    pg = pg[~pg["gauge_id"].isin(set(m[idc].map(norm_id)))]

rungs = []
for r in a.rung:
    label, rx = r.split("=", 1)
    hit = sorted(x for x in pg["run"].unique() if re.search(rx, x))
    if len(hit) != 1:
        raise SystemExit(f"rung '{label}': regex '{rx}' matched {len(hit)} runs: {hit[:12]}")
    rungs.append((label, hit[0]))
    print(f"{label:>14s} = {hit[0]}")

L, Sx = [], []
for sea, d in pg.groupby("season"):
    w = d[d["run"].isin([r for _, r in rungs])].pivot(index="gauge_id", columns="run", values="nse")
    per = {lab: int(w[r].notna().sum()) if r in w else 0 for lab, r in rungs}
    w = w.reindex(columns=[r for _, r in rungs]).dropna()
    print(f"\n=== season = {sea}: {len(w)} gauges common to all rungs (per rung: {per}) ===")
    if len(w) < 3:
        continue
    kg = d.pivot(index="gauge_id", columns="run", values="kge").reindex(index=w.index)
    bt = d.pivot(index="gauge_id", columns="run", values="beta").reindex(index=w.index)
    for lab, r in rungs:
        L.append(dict(season=sea, rung=lab, run=r, n=len(w), nse=w[r].median(), nse_q25=w[r].quantile(.25),
                      nse_q75=w[r].quantile(.75), kge=kg[r].median(), beta=bt[r].median(), frac_nse_pos=(w[r] > 0).mean()))
    for (l0, r0), (l1, r1) in zip(rungs[:-1], rungs[1:]):
        dd = w[r1] - w[r0]
        meds = np.median(rng.choice(dd.values, (a.n_boot, len(dd)), replace=True), axis=1)
        try:
            p = wilcoxon(dd.values).pvalue
        except ValueError:
            p = np.nan
        Sx.append(dict(season=sea, step=f"{l0} -> {l1}", n=len(dd), d_med=dd.median(), lo=np.percentile(meds, 2.5),
                       hi=np.percentile(meds, 97.5), win=(dd > 0).mean(), p=p))
    pd.set_option("display.width", 220)
    print(pd.DataFrame([x for x in L if x["season"] == sea]).drop(columns=["season", "run"]).round(3).to_string(index=False))
    print(pd.DataFrame([x for x in Sx if x["season"] == sea]).drop(columns=["season"]).round(3).to_string(index=False))
pd.DataFrame(L).to_csv(os.path.join(a.out, "ladder.csv"), index=False)
pd.DataFrame(Sx).to_csv(os.path.join(a.out, "ladder_steps.csv"), index=False)
print(f"\nwrote {a.out}/ladder.csv and ladder_steps.csv")
