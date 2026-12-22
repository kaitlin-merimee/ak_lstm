#!/usr/bin/env python
"""Do the models beat the gauge's own seasonal climatology?

Reference = bench_fourier_insample: the 2-harmonic seasonal curve fitted to each gauge's OWN record
(WY1982-2010), scored on WY2011-2024 - a gauged, temporally out-of-sample climatology (Tier 2).
For each model: median NSE, the reference's median NSE on the same gauges, paired median difference
(bootstrap 95% CI), fraction of gauges where the model beats the reference, Wilcoxon p.
Open water and all season. Reads per_gauge.csv only.   python src/beats_climatology.py
Add models with --run 'LABEL=REGEX' (each regex must match exactly one run).
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import figlib as fl

DEFAULT = [
    "zero-shot, statics_embed=^abl_c3_statics_embed_\\d{4}_\\d{6}$",
    "zero-shot, h1024 (T0)=^bench_c3_h1024_wd1e5_nse_v3_\\d{4}_\\d{6}$",
    "zero-shot, S0 forecastable=^donorv4_fcast_s42_S0_global_all_",
    "zero-shot, no-GRDC donors=^donorv4_fcast_s42_D_no_grdc_",
    "zero-shot, S1 snow fraction=^donorv4_fcast_s42_S1_snowfrac_",
    "fine-tuned, other river systems=^ft_t2_statics_embed_spatial5$",
    "fine-tuned, all other gauges=^ft_t2_statics_embed_loo$",
    "fine-tuned S0, all other gauges=^ft_t2_S0fcast_loo$",
    "target gauge included=^ceiling_abl_c3_statics_embed_",
    "Fourier regionalised (LOO)=^bench_fourier_ridge_loo$",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="^bench_fourier_insample$")
    ap.add_argument("--run", action="append", metavar="LABEL=REGEX")
    ap.add_argument("--out", default="results/beats_climatology")
    a = ap.parse_args()
    specs = a.run or DEFAULT
    rows = []
    for season in ("ow", "all"):
        pg = fl.load_per_gauge(season)
        w = pg.pivot(index="g", columns="run", values="nse")
        ref = fl.match_one(a.reference, list(w.columns), "reference")
        if ref is None:
            raise SystemExit("reference not found in any per_gauge.csv (it is scored in eval_gate_v4/ceiling_vs_fourier_insample)")
        for spec in specs:
            label, rx = spec.split("=", 1)
            run = fl.match_one(rx, list(w.columns), label)
            if run is None:
                continue
            d = (w[run] - w[ref]).dropna()
            if len(d) < 8:
                fl.log(f"  too few gauges for {label} ({len(d)})")
                continue
            lo, hi = fl.boot_median(d.to_numpy())
            rows.append({"season": season, "model": label, "n": len(d),
                         "nse_model": w.loc[d.index, run].median(), "nse_climatology": w.loc[d.index, ref].median(),
                         "delta": d.median(), "ci_lo": lo, "ci_hi": hi, "beats_frac": (d > 0).mean(),
                         "p": wilcoxon(d).pvalue if (d != 0).any() else np.nan})
    t = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    t.to_csv(os.path.join(a.out, "beats_climatology.csv"), index=False)
    pd.set_option("display.width", 200)
    for s, g in t.groupby("season", sort=False):
        print(f"\n=== {'open water' if s == 'ow' else 'all season'}: model vs the gauge's own seasonal climatology "
              f"(fitted WY1982-2010, scored WY2011-2024)")
        print(g.drop(columns="season").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nwrote {a.out}/beats_climatology.csv")


if __name__ == "__main__":
    main()
