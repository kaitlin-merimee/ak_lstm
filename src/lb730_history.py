#!/usr/bin/env python
"""lb730_history.py -- why did lb730's zero-shot advantage disappear?

Compares lb730 against its same-generation baseline (paired, per gauge, open-water NSE)
across three generations of donor pool, all scored on the 14-year window:
  old : leaky pool, before dedupe/management filter (+ 2 extra lb730 seeds)
  c2  : deduped pool (37 in-domain donors removed), no management filter
  c3  : deduped + dor<5 / ire<2 management filter (current)
on three gauge sets:
  file    : every gauge scored in that generation's file
  today   : today's evaluation set (scored_ow in v4 assignments, managed removed)
  leaked / not-leaked : today's set split by whether a duplicate of the gauge's reach
                        was in the OLD donor pool (Sep 8 leak list)
Seed noise: the three old lb730 seeds against each other.
Reads only alaska_eval_metrics.csv files (columns basin, NSE_ow, n_ow).
"""
import argparse
import itertools
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

GEN = {
    "old": ("runs/bench_cudalstm_h1024_wd1e5_nse_v3_1707_172539",
            ["runs/lookback_nse_v3_lb730_2908_152657", "runs/lookback_nse_v3_lb730_s43_0409_165253",
             "runs/lookback_nse_v3_lb730_s44_0409_174234"]),
    "c2": ("runs/bench_c2_h1024_wd1e5_nse_v3_0909_144815", ["runs/lookback_c2_lb730_1109_205920"]),
    "c3": ("runs/bench_c3_h1024_wd1e5_nse_v3_2609_003427", ["runs/lookback_c3_lb730_2809_102004"]),
}
# Sep 8 leak: eval gauges whose reach had a HYSETS/GRDC duplicate within 5 km in the old pool.
# The memory note lists 10 of the 11; add the 11th with --leaked-extra if you have it.
LEAKED = {"15129000", "15041200", "15024800", "15281000", "15284000", "15292700",
          "15214000", "15292000", "15266300", "15266110"}


def load(run):
    d = pd.read_csv(f"{run}/alaska_eval_metrics.csv")
    d["g"] = d.basin.astype(str).str.replace("akmaritime_", "", regex=False)
    return d.set_index("g")["NSE_ow"].dropna()


def rng_ci(x, n=4000, seed=0):
    r = np.random.default_rng(seed)
    x = np.asarray(x)
    if len(x) < 3:
        return np.nan, np.nan
    m = np.median(x[r.integers(0, len(x), (n, len(x)))], axis=1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assign", default="data/protocol/basin_assignments_v4.csv")
    ap.add_argument("--managed", default="data/protocol/managed_flags_v4.csv")
    ap.add_argument("--leaked-extra", nargs="*", default=[])
    ap.add_argument("--out", default="results/lb730_history.csv")
    a = ap.parse_args()
    leaked = LEAKED | set(a.leaked_extra)

    asg = pd.read_csv(a.assign, dtype=str)
    asg["g"] = asg.basin_id.str.replace("akmaritime_", "", regex=False)
    man = pd.read_csv(a.managed, dtype={"gauge_id": str})
    excl = set(man[man.action == "exclude"].gauge_id)
    today = set(asg[(asg.scored_ow == "True") & ~asg.g.isin(excl)].g)

    rows = []
    for gen, (base, lbs) in GEN.items():
        b = load(base)
        for k, lb in enumerate(lbs):
            l = load(lb)
            sets = {"file": set(b.index) & set(l.index), "today": today,
                    "today_leaked": today & leaked, "today_not_leaked": today - leaked}
            for sname, gs in sets.items():
                gs = sorted(set(gs) & set(b.index) & set(l.index))
                d = (l[gs] - b[gs])
                lo, hi = rng_ci(d.values)
                rows.append(dict(gen=gen, lb730_run=lb.split("/")[-1], seed=k, gauges=sname, n=len(gs),
                                 base_med=b[gs].median(), lb730_med=l[gs].median(),
                                 diff_of_medians=l[gs].median() - b[gs].median(),
                                 paired_med=d.median(), ci_lo=lo, ci_hi=hi,
                                 p=wilcoxon(d).pvalue if len(d) > 5 and (d != 0).any() else np.nan,
                                 lb730_wins=(d > 0.02).sum(), losses=(d < -0.02).sum()))
    R = pd.DataFrame(rows)
    R.to_csv(a.out, index=False)
    pd.set_option("display.width", 220)
    print("lb730 minus same-generation baseline, open-water NSE (paired per gauge; CI = gauge bootstrap)\n")
    print(R.drop(columns=["lb730_run"]).round(3).to_string(index=False))

    # seed noise among the old lb730 seeds
    seeds = [load(r) for r in GEN["old"][1]]
    print("\nSeed noise, old lb730 (3 seeds): median NSE per seed and paired seed-vs-seed differences")
    for gname, gs0 in [("file", None), ("today", today)]:
        meds = []
        for s in seeds:
            gs = sorted((set(s.index) if gs0 is None else gs0) & set.intersection(*[set(x.index) for x in seeds]))
            meds.append(s[gs].median())
        print(f"  {gname:6s} n={len(gs)}  medians: " + ", ".join(f"{m:.3f}" for m in meds)
              + f"   spread (max-min) = {max(meds) - min(meds):.3f}")
        for (i, x), (j, y) in itertools.combinations(enumerate(seeds), 2):
            d = (x[gs] - y[gs])
            print(f"     seed {i} vs {j}: median paired diff {d.median():+.3f}, "
                  f"median |per-gauge diff| {d.abs().median():.3f}, max |diff| {d.abs().max():.2f}")
    print(f"\nLeak list used ({len(leaked)} gauges): {sorted(leaked)}")
    print(f"Today's set: {len(today)} gauges (scored_ow, managed removed)")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
