#!/usr/bin/env python
"""Donor v4 zero-shot summary from an eval_protocol per_gauge.csv.

Open water, scored gauges only; managed gauges (managed_flags_v4.csv, action=exclude) removed
unless --keep-managed. Writes to --out and prints:
  runs.csv   per run: median NSE / KGE / beta overall and by regime, paired vs S0 of the same tier
  pairs.csv  each pool vs its size-matched random control: overall and per regime
Paired stats: median of per-gauge differences, gauge-bootstrap 95% CI, win fraction, Wilcoxon p.
Single seed: treat every difference as provisional until the s43/s44 replicates land.
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument("--per-gauge", default="results/eval_donor_v4/all_vs_S0/per_gauge.csv")
ap.add_argument("--managed", default="data/protocol/managed_flags_v4.csv")
ap.add_argument("--keep-managed", action="store_true")
ap.add_argument("--season", default="ow")
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--out", default="results/eval_donor_v4/summary")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(1)
REGIMES = ["melt", "snow", "rain"]
TARGET = {"R_melt": "melt", "R_snow": "snow", "R_rain": "rain"}  # pre-registered regime pools


def norm_id(s):
    return re.sub(r"^[^0-9]*", "", str(s)).strip()


def short(r):
    return re.sub(r"^donorv4_(.*)_\d{4}_\d{6}$", r"\1", r)


def tier_of(r):
    m = re.match(r"^donorv4_([a-z]+_s\d+)_", r)
    return m.group(1) if m else None


def paired(x, y):
    d = (x - y).dropna()
    out = dict(n=len(d), d_med=np.nan, lo=np.nan, hi=np.nan, win=np.nan, p=np.nan)
    if len(d) < 3:
        return out
    meds = np.median(rng.choice(d.values, (a.n_boot, len(d)), replace=True), axis=1)
    try:
        p = wilcoxon(d.values).pvalue
    except ValueError:
        p = np.nan
    out.update(d_med=np.median(d), lo=np.percentile(meds, 2.5), hi=np.percentile(meds, 97.5),
               win=(d > 0).mean(), p=p)
    return out


pg = pd.read_csv(a.per_gauge, dtype={"gauge_id": str})
pg["gauge_id"] = pg["gauge_id"].map(norm_id)
pg = pg[(pg["season"] == a.season) & (pg["scored"].astype(str).str.lower() == "true")]

excl = set()
if not a.keep_managed and os.path.exists(a.managed):
    m = pd.read_csv(a.managed, dtype=str)
    idc = next(c for c in m.columns if re.search("gauge|site|station|basin", c, re.I))
    if "action" in m.columns:
        m = m[m["action"].str.lower() == "exclude"]
    excl = set(m[idc].map(norm_id))
present = sorted(excl & set(pg["gauge_id"]))
pg = pg[~pg["gauge_id"].isin(excl)]
print(f"season={a.season}  managed removed: {len(present)} {present}")
print(f"gauges analysed: {pg['gauge_id'].nunique()}")

nse = pg.pivot_table(index="gauge_id", columns="run", values="nse")
kge = pg.pivot_table(index="gauge_id", columns="run", values="kge")
beta = pg.pivot_table(index="gauge_id", columns="run", values="beta")
reg = pg.drop_duplicates("gauge_id").set_index("gauge_id")["regime"]
print("regime counts:", reg.value_counts().to_dict())

runs = list(nse.columns)
s0 = {tier_of(r): r for r in runs if "_S0_global_all_" in r}
first_s0 = next(iter(s0.values()), None)

rows = []
for r in runs:
    row = dict(run=short(r), n=int(nse[r].notna().sum()), nse_med=nse[r].median(),
               kge_med=kge[r].median(), beta_med=beta[r].median())
    for g in REGIMES:
        idx = reg.index[reg == g]
        row[f"nse_{g}"] = nse.loc[idx, r].median()
        row[f"n_{g}"] = int(nse.loc[idx, r].notna().sum())
    base = s0.get(tier_of(r), first_s0)
    if base and r != base:
        st = paired(nse[r], nse[base])
        row.update({f"vsS0_{k}": v for k, v in st.items() if k != "n"})
    rows.append(row)
rt = pd.DataFrame(rows).sort_values("nse_med", ascending=False)
rt.to_csv(f"{a.out}/runs.csv", index=False)
pd.set_option("display.width", 250)
print("\n[1] Runs (vsS0_* = paired NSE difference vs S0 of the same tier)")
print(rt.round(3).to_string(index=False))

prs = []
for c in runs:
    mt = re.match(r"^donorv4_([a-z]+_s\d+)_X_rand_n(\d+)_for_(.+)_\d{4}_\d{6}$", c)
    if not mt:
        continue
    tier, n_donors, pool = mt.groups()
    pr = [r for r in runs if re.match(rf"^donorv4_{tier}_{re.escape(pool)}_\d{{4}}_\d{{6}}$", r)]
    if not pr:
        continue
    p = pr[0]
    for scope in ["all"] + REGIMES:
        idx = nse.index if scope == "all" else reg.index[reg == scope]
        st = paired(nse.loc[idx, p], nse.loc[idx, c])
        prs.append(dict(tier=tier, pool=pool, n_donors=int(n_donors), scope=scope,
                        target=(TARGET.get(pool) == scope), pool_nse=nse.loc[idx, p].median(),
                        ctrl_nse=nse.loc[idx, c].median(), **st))
if prs:
    pt = pd.DataFrame(prs)
    pt.to_csv(f"{a.out}/pairs.csv", index=False)
    print("\n[2] Pool vs size-matched control (d = pool - control; target=True is the pre-registered test)")
    print(pt.round(3).to_string(index=False))
else:
    print("\n[2] No pool/control pairs scored yet.")
print(f"\nwrote {a.out}/runs.csv" + (f", {a.out}/pairs.csv" if prs else ""))
