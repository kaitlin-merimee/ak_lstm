#!/usr/bin/env python
"""regime_table.py - median skill by regime for every scored run, zero-shot and fine-tuned.

Reads the per_gauge.csv files that eval_protocol.py writes (gate, joint, ceiling, donor eval dirs),
keeps scored gauges, removes managed gauges (managed_flags_v4.csv, action=exclude) unless
--keep-managed, and writes for every season label found in the files:
  regime_table.csv   run x season x regime: n gauges, median NSE / KGE / beta
  regime_paired.csv  each run minus --baseline on the same gauges, per regime
                     (median paired difference, win fraction, Wilcoxon p)
A run that appears in several eval dirs is counted once. No GPU, no model runs.
"""
import argparse, glob, os, re
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument("--glob", nargs="+", default=["results/eval_gate_v4/*/per_gauge.csv",
                                              "results/eval_donor_v4/all_vs_S0/per_gauge.csv"])
ap.add_argument("--skip", default="_pre_nov02", help="regex: eval dirs to ignore")
ap.add_argument("--managed", default="data/protocol/managed_flags_v4.csv")
ap.add_argument("--keep-managed", action="store_true")
ap.add_argument("--baseline", default=None, help="regex naming ONE run to pair every other run against")
ap.add_argument("--show", default=".", help="regex: which runs to print (all are written to csv)")
ap.add_argument("--out", default="results/regime_table")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
REG = ["all", "melt", "snow", "rain"]
norm_id = lambda s: re.sub(r"^[^0-9]*", "", str(s)).strip()

files = sorted(f for g in a.glob for f in glob.glob(g) if not re.search(a.skip, f))
if not files:
    raise SystemExit("no per_gauge.csv matched: " + " ".join(a.glob))
parts = []
for f in files:
    d = pd.read_csv(f, dtype={"gauge_id": str})
    d["src"] = os.path.basename(os.path.dirname(f))
    parts.append(d)
    print(f"{f}: {d['run'].nunique()} runs, {len(d)} rows")
pg = pd.concat(parts, ignore_index=True)
pg["gauge_id"] = pg["gauge_id"].map(norm_id)
pg = pg[pg["scored"].astype(str).str.lower() == "true"]
pg["regime"] = pg["regime"].astype(str).str.lower()

if not a.keep_managed and os.path.exists(a.managed):
    m = pd.read_csv(a.managed, dtype=str)
    idc = next(c for c in m.columns if re.search("gauge|site|station|basin", c, re.I))
    if "action" in m.columns:
        m = m[m["action"].str.lower() == "exclude"]
    excl = set(m[idc].map(norm_id))
    print(f"managed removed: {len(excl & set(pg['gauge_id']))} of {len(excl)} listed gauges present")
    pg = pg[~pg["gauge_id"].isin(excl)]
elif not a.keep_managed:
    print(f"WARNING: {a.managed} not found - managed gauges NOT removed")

# same run scored in several eval dirs: keep one copy, warn if the copies disagree
k = ["run", "gauge_id", "season"]
sp = pg.groupby(k)["nse"].agg(lambda x: x.max() - x.min())
if (sp > 1e-6).any():
    print(f"WARNING: {int((sp > 1e-6).sum())} run/gauge/season rows differ between eval dirs "
          f"(max {sp.max():.4f}); first copy kept. Runs: {sorted(set(sp[sp > 1e-6].index.get_level_values(0)))[:8]}")
pg = pg.drop_duplicates(k)
print("season labels:", sorted(pg["season"].unique()), "| regimes:", sorted(pg["regime"].unique()))

rows = []
for (run, sea), d in pg.groupby(["run", "season"]):
    for r in REG:
        s = d if r == "all" else d[d["regime"] == r]
        if len(s):
            rows.append(dict(run=run, season=sea, regime=r, n=len(s), nse=s["nse"].median(),
                             kge=s["kge"].median(), beta=s["beta"].median(), src=s["src"].iloc[0]))
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(a.out, "regime_table.csv"), index=False)

pd.set_option("display.width", 250, "display.max_rows", 2000, "display.max_colwidth", 70)
for sea in sorted(tab["season"].unique()):
    t = tab[(tab["season"] == sea) & tab["run"].str.contains(a.show)]
    w = t.pivot(index="run", columns="regime", values="nse").reindex(columns=REG)
    n = t.pivot(index="run", columns="regime", values="n").reindex(columns=REG)
    w.insert(0, "n(all/melt/snow/rain)", n.fillna(0).astype(int).astype(str).agg("/".join, axis=1))
    print(f"\n=== median NSE by regime, season = {sea} ===")
    print(w.sort_values("all", ascending=False).round(3).to_string())

if a.baseline:
    base = sorted(r for r in pg["run"].unique() if re.search(a.baseline, r))
    if len(base) != 1:
        raise SystemExit(f"--baseline must match exactly one run, matched {len(base)}: {base[:10]}")
    base = base[0]
    out = []
    for sea, d in pg.groupby("season"):
        b = d[d["run"] == base].set_index("gauge_id")
        for run, x in d[d["run"] != base].groupby("run"):
            x = x.set_index("gauge_id")
            for r in REG:
                ids = x.index.intersection(b.index)
                if r != "all":
                    ids = ids[b.loc[ids, "regime"] == r]
                dd = (x.loc[ids, "nse"] - b.loc[ids, "nse"]).dropna()
                if len(dd) < 3:
                    continue
                try:
                    p = wilcoxon(dd.values).pvalue
                except ValueError:
                    p = np.nan
                out.append(dict(run=run, baseline=base, season=sea, regime=r, n=len(dd),
                                run_nse=x.loc[dd.index, "nse"].median(), base_nse=b.loc[dd.index, "nse"].median(),
                                d_med=dd.median(), win=(dd > 0).mean(), p=p))
    pr = pd.DataFrame(out)
    pr.to_csv(os.path.join(a.out, "regime_paired.csv"), index=False)
    print(f"\n=== each run minus {base} (same gauges) ===")
    print(pr[pr["run"].str.contains(a.show)].round(3).to_string(index=False))
print(f"\nwrote {a.out}/regime_table.csv" + (f" and regime_paired.csv" if a.baseline else ""))
