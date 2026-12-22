#!/usr/bin/env python3
"""
act3_headline.py — did fine-tuning help, which base won, and are we any good?

Answers three questions:
  1. Mean/median dNSE (fine-tuned - zero-shot), paired per basin, per base, per scheme.
  2. Which base model is best after fine-tuning, under loo and under sp5.
  3. How the fine-tuned models sit against the DOY-climatology benchmark.

Run from the repo root. Adjust ACT1_CSV / ACT3_CSV and ZS_RUN if the paths or
run names differ.
"""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ACT1_CSV = "figures/act1/act1_per_basin_metrics.csv"
ACT3_CSV = "figures/act3/act3_per_basin_metrics.csv"

# act3 base name -> the act1 zero-shot run that is the same model, untouched.
# CHECK THESE against the run names in act1's `run` column before trusting output.
ZS_RUN = {
    "R_melt":        "strat_R_melt_2507_002315",
    "nse_v3":        "bench_cudalstm_h1024_wd1e5_nse_v3_1707_172539",
    "statics_embed": "abl_statics_embed_2507_002316",
    "ealstm":        "bench_ealstm_h1024_wd1e5_0507_202802",
}

DROP_BASINS = {"akmaritime_15019990"}   # obs scale-wrong; NSE meaningless there


def main():
    a1 = pd.read_csv(ACT1_CSV)
    a3 = pd.read_csv(ACT3_CSV)

    print("act1 runs present:")
    for r in sorted(a1.run.unique()):
        print("   ", r)
    missing = [v for v in ZS_RUN.values() if v not in set(a1.run)]
    if missing:
        print("\n!! ZS_RUN names not found in act1 — fix the mapping first:")
        for m in missing:
            print("   ", m)
        return

    # zero-shot side, renamed to base
    zs = a1[a1.run.isin(ZS_RUN.values())].copy()
    inv = {v: k for k, v in ZS_RUN.items()}
    zs["base"] = zs.run.map(inv)
    zs = zs[["basin", "base", "NSE", "beta"]].rename(
        columns={"NSE": "NSE_zs", "beta": "beta_zs"})

    ft = a3[["basin", "base", "scheme", "NSE", "beta"]].rename(
        columns={"NSE": "NSE_ft", "beta": "beta_ft"})

    m = ft.merge(zs, on=["basin", "base"], how="inner")
    m = m[~m.basin.isin(DROP_BASINS)]
    m = m.dropna(subset=["NSE_ft", "NSE_zs"])
    m["dNSE"] = m.NSE_ft - m.NSE_zs

    print(f"\npaired rows: {len(m)}   basins: {m.basin.nunique()}")

    # ---- Q1: did fine-tuning help? ------------------------------------------
    print("\n=== dNSE (fine-tuned - zero-shot), paired per basin ===")
    rows = []
    for (base, scheme), g in m.groupby(["base", "scheme"]):
        try:
            stat, p = wilcoxon(g.NSE_ft, g.NSE_zs)
        except ValueError:
            p = np.nan
        rows.append({
            "base": base, "scheme": scheme, "n": len(g),
            "NSE_zs_med": g.NSE_zs.median(),
            "NSE_ft_med": g.NSE_ft.median(),
            "dNSE_med": g.dNSE.median(),
            "dNSE_mean": g.dNSE.mean(),
            "frac_improved": (g.dNSE > 0).mean(),
            "wilcoxon_p": p,
        })
    out = pd.DataFrame(rows).sort_values(["scheme", "dNSE_med"], ascending=[True, False])
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---- Q2: which base is best after fine-tuning? --------------------------
    print("\n=== ranking after fine-tuning (by median NSE) ===")
    for scheme, g in m.groupby("scheme"):
        r = (g.groupby("base")
               .agg(n=("NSE_ft", "size"),
                    NSE_med=("NSE_ft", "median"),
                    NSE_mean=("NSE_ft", "mean"),
                    frac_pos=("NSE_ft", lambda s: (s > 0).mean()),
                    beta_med=("beta_ft", "median"))
               .sort_values("NSE_med", ascending=False))
        print(f"\n-- {scheme} --")
        print(r.to_string(float_format=lambda v: f"{v:.3f}"))

    # ---- Q3: any good? ------------------------------------------------------
    # NSE > 0 means beating the mean-flow benchmark. If act1 carries a
    # per-basin DOY-climatology NSE column, we use it as the real bar.
    print("\n=== skill benchmarks ===")
    clim_col = next((c for c in a1.columns if "clim" in c.lower()), None)
    if clim_col:
        clim = (a1[["basin", clim_col]].drop_duplicates("basin")
                  .rename(columns={clim_col: "NSE_clim"}))
        mc = m.merge(clim, on="basin", how="left")
        print(f"using act1 column '{clim_col}' as climatology benchmark")
        for (base, scheme), g in mc.groupby(["base", "scheme"]):
            beat = (g.NSE_ft > g.NSE_clim).mean()
            print(f"   {base:<15} {scheme:<4} beats climatology at "
                  f"{beat:5.1%} of {len(g)} basins")
    else:
        print("no climatology column found in act1 — showing NSE>0 only")
        for (base, scheme), g in m.groupby(["base", "scheme"]):
            print(f"   {base:<15} {scheme:<4} NSE>0 at {(g.NSE_ft > 0).mean():5.1%}")

    m.to_csv("figures/act3/act3_paired_dnse.csv", index=False)
    print("\nwrote figures/act3/act3_paired_dnse.csv")


if __name__ == "__main__":
    main()
