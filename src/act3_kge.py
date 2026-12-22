#!/usr/bin/env python3
"""
act3_kge.py — recompute metrics from the pickles with KGE alongside NSE.

Reads streamflow_obs / streamflow_sim straight out of test_results.p for both
the zero-shot runs and the 293 fine-tune folds, so nothing needs re-running.

Outputs:
  figures/act3/metrics_all.csv    per basin x run: NSE, KGE, r, alpha, beta
  figures/act3/paired_kge.csv     fine-tuned vs zero-shot, paired per basin
and prints the dNSE / dKGE table with Wilcoxon p-values.

Usage:
    python src/act3_kge.py
    python src/act3_kge.py --epoch-zs 20 --epoch-ft 8
"""

import argparse
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

# act3 base name -> zero-shot run dir name (same mapping as act3_headline.py)
ZS_RUN = {
    "R_melt":        "strat_R_melt_2507_002315",
    "nse_v3":        "bench_cudalstm_h1024_wd1e5_nse_v3_1707_172539",
    "statics_embed": "abl_statics_embed_2507_002316",
    "ealstm":        "bench_ealstm_h1024_wd1e5_0507_202802",
}

DROP_BASINS = {"akmaritime_15019990"}
STAMP = re.compile(r"_\d{4}_\d{6}$")


def metrics(obs, sim):
    """NSE, KGE and KGE's three components. NaN when unscoreable."""
    obs = np.asarray(obs, dtype=float).flatten()
    sim = np.asarray(sim, dtype=float).flatten()
    m = np.isfinite(obs) & np.isfinite(sim)
    o, s = obs[m], sim[m]
    out = dict(n_valid=len(o), NSE=np.nan, KGE=np.nan,
               r=np.nan, alpha=np.nan, beta=np.nan)
    if len(o) < 2:
        return out
    o_std, o_mean = o.std(), o.mean()
    if o_std == 0 or o_mean == 0:
        return out
    out["NSE"] = 1 - ((s - o) ** 2).sum() / ((o - o_mean) ** 2).sum()
    r = np.corrcoef(o, s)[0, 1]
    alpha = s.std() / o_std
    beta = s.mean() / o_mean
    if np.isfinite(r):
        out["KGE"] = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    out.update(r=r, alpha=alpha, beta=beta)
    return out


def read_run(run_dir: Path, epoch: int):
    """Yield (basin, metrics dict) for one run dir, or nothing if no pickle."""
    p = run_dir / "test" / f"model_epoch{epoch:03d}" / "test_results.p"
    if not p.exists():
        hits = sorted(run_dir.glob("test/model_epoch*/test_results.p"))
        if not hits:
            return
        p = hits[-1]
    with open(p, "rb") as fh:
        res = pickle.load(fh)
    for basin, d in res.items():
        try:
            xr_ = d["1D"]["xr"]
            yield basin, metrics(xr_["streamflow_obs"].values,
                                 xr_["streamflow_sim"].values)
        except (KeyError, TypeError):
            continue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--epoch-zs", type=int, default=20)
    ap.add_argument("--epoch-ft", type=int, default=8)
    args = ap.parse_args()

    runs = args.repo / "runs"
    rows = []

    # ---- zero-shot ----------------------------------------------------------
    for base, run in ZS_RUN.items():
        d = runs / run
        if not d.exists():
            print(f"!! missing zero-shot run dir: {d}")
            continue
        got = 0
        for basin, m in read_run(d, args.epoch_zs):
            rows.append(dict(basin=basin, base=base, scheme="zeroshot", **m))
            got += 1
        print(f"zero-shot {base:<15} {got:>4} basins  ({run})")

    # ---- fine-tuned ---------------------------------------------------------
    ft_dirs = sorted(d for d in runs.glob("finetune_*") if d.is_dir())
    print(f"\nfine-tune run dirs: {len(ft_dirs)}")
    for d in ft_dirs:
        stem = STAMP.sub("", d.name)[len("finetune_"):]
        # stem looks like <base>_loo_<gaugeid> or <base>_sp<k>_<foldid>
        mm = re.match(r"(.+?)_(loo|sp\d+)_(.+)$", stem)
        if not mm:
            print(f"   ?? cannot parse: {d.name}")
            continue
        base, scheme, fold = mm.groups()
        scheme = "loo" if scheme == "loo" else "sp5"
        for basin, m in read_run(d, args.epoch_ft):
            rows.append(dict(basin=basin, base=base, scheme=scheme,
                             fold=fold, **m))

    df = pd.DataFrame(rows)
    outdir = args.repo / "figures" / "act3"
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / "metrics_all.csv", index=False)
    print(f"\nwrote {outdir/'metrics_all.csv'}  ({len(df)} rows)")

    # For loo, the only meaningful row per basin is its own held-out fold.
    # For sp5, each basin appears in exactly one fold. Keep the row whose
    # fold contains the basin's gauge id where that applies; otherwise the
    # collection already emitted one row per (basin, base, scheme).
    ft = df[df.scheme != "zeroshot"].copy()
    if "fold" in ft.columns:
        gid = ft.basin.str.replace("akmaritime_", "", regex=False)
        own = ft.fold.astype(str) == gid
        if own.any():
            keep_loo = ft[(ft.scheme == "loo") & own]
            keep_sp5 = ft[ft.scheme == "sp5"]
            ft = pd.concat([keep_loo, keep_sp5], ignore_index=True)
            print(f"loo rows restricted to own-basin folds: {len(keep_loo)}")

    zs = (df[df.scheme == "zeroshot"][["basin", "base", "NSE", "KGE"]]
          .rename(columns={"NSE": "NSE_zs", "KGE": "KGE_zs"}))
    ft = ft[["basin", "base", "scheme", "NSE", "KGE", "r", "alpha", "beta"]] \
        .rename(columns={"NSE": "NSE_ft", "KGE": "KGE_ft"})

    m = ft.merge(zs, on=["basin", "base"], how="inner")
    m = m[~m.basin.isin(DROP_BASINS)].dropna(
        subset=["NSE_ft", "NSE_zs", "KGE_ft", "KGE_zs"])
    m["dNSE"] = m.NSE_ft - m.NSE_zs
    m["dKGE"] = m.KGE_ft - m.KGE_zs
    m.to_csv(outdir / "paired_kge.csv", index=False)

    print(f"\npaired rows {len(m)}   basins {m.basin.nunique()}")
    out = []
    for (base, scheme), g in m.groupby(["base", "scheme"]):
        def wp(a, b):
            try:
                return wilcoxon(a, b).pvalue
            except ValueError:
                return np.nan
        out.append({
            "base": base, "scheme": scheme, "n": len(g),
            "NSE_zs": g.NSE_zs.median(), "NSE_ft": g.NSE_ft.median(),
            "dNSE": g.dNSE.median(), "p_NSE": wp(g.NSE_ft, g.NSE_zs),
            "KGE_zs": g.KGE_zs.median(), "KGE_ft": g.KGE_ft.median(),
            "dKGE": g.dKGE.median(), "p_KGE": wp(g.KGE_ft, g.KGE_zs),
            "r": g.r.median(), "alpha": g.alpha.median(), "beta": g.beta.median(),
        })
    t = pd.DataFrame(out).sort_values(["scheme", "dKGE"], ascending=[True, False])
    print()
    print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\nranking after fine-tuning, by median KGE:")
    for scheme, g in m.groupby("scheme"):
        r = (g.groupby("base").KGE_ft.median().sort_values(ascending=False))
        print(f"  {scheme}: " + ", ".join(f"{k}={v:.3f}" for k, v in r.items()))


if __name__ == "__main__":
    main()
