#!/usr/bin/env python
"""gen_folds_v4.py -- fine-tuning folds on the v4 evaluation set (80 gauges,
basin polygon rule v1), following protocol v0.4 §5.1.

Replaces gen_folds.py for c3 (that one filters on a c2 metrics table, builds
k-means folds and still drops the Unuk). Writes the SAME manifest schema, so
gen_gate_finetunes.py reads it unchanged.

Per-gauge flags are computed from the corrected CSVs exactly as
build_basin_assignments.py does:
  n_obs_train  : streamflow obs 1981-10-01 .. 2010-09-30
  n_obs_ow     : obs in WY2011-2024 (2010-10-01 .. 2024-09-30), months 4-10
  eligible     : n_obs_train >= 365   (may appear in a fine-tuning train list)
  scored       : n_obs_ow   >= 365    (open-water scoring, the primary metric)

Schemes (train/val lists contain ONLY eligible gauges, so no basin without
training-window data ever enters a training list; val = train because NH
splits by period):
  loo        one fold per gauge that is eligible AND scored:
             train = every other eligible gauge, test = that gauge
  alleligible one model trained on all eligible gauges; test = scored gauges
             that are NOT eligible (the short-record gauges) -- this model also
             serves the ungauged domain
  spatial5   river-system folds from spatial_folds_v4.csv (Kfold_group):
             train = eligible gauges outside fold k, test = every gauge in fold k

    python src/gen_folds_v4.py                       # dry run: counts only
    python src/gen_folds_v4.py --write --bases h1024 fconly fcstatics fcstatics_embed statics_embed ealstm lb730 lb1460
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

TS = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN/caravan_unified/timeseries/csv/akmaritime")
TRAIN_WIN = ("1981-10-01", "2010-09-30")
SCORE_WIN = ("2010-10-01", "2024-09-30")
OW_MONTHS = range(4, 11)
MIN_OBS = 365

# c3 backbones: key -> run dir (relative to runs/); resolved and checked at --write
BASES = {
    "h1024": "bench_c3_h1024_wd1e5_nse_v3_2609_003427",
    "fconly": "bench_c3_fconly_h1024_wd1e5_nse_v3_2509_001646",
    "fcstatics": "bench_c3_fcstatics_h1024_wd1e5_nse_v3_2509_090135",
    "fcstatics_embed": "abl_c3_fcstatics_embed_2609_081010",
    "statics_embed": "abl_c3_statics_embed_2809_021525",
    "ealstm": "bench_c3_ealstm_lb730_2409_230405/continue_training_from_epoch006",
    "lb730": "lookback_c3_lb730_2809_102004",
    "lb1460": "lookback_c3_lb1460_2909_184226",
}


def flags(basin):
    f = TS / f"{basin}.csv"
    if not f.exists():
        sys.exit(f"missing timeseries {f}")
    q = pd.read_csv(f, usecols=["date", "streamflow"], parse_dates=["date"]).set_index("date").streamflow
    tr = q.loc[TRAIN_WIN[0]:TRAIN_WIN[1]]
    sc = q.loc[SCORE_WIN[0]:SCORE_WIN[1]]
    return int(tr.notna().sum()), int(sc[sc.index.month.isin(OW_MONTHS)].notna().sum())


def write_list(p, items):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(items) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-list", default="data/basin_lists/v4/maritime_eval_v4.txt")
    ap.add_argument("--folds", default="data/qc/spatial_folds_v4.csv")
    ap.add_argument("--outdir", default="configs/folds_v4")
    ap.add_argument("--manifest", default="configs/finetune_manifest_v4.csv")
    ap.add_argument("--flags-out", default="data/protocol/ft_flags_v4.csv")
    ap.add_argument("--bases", nargs="*", default=list(BASES))
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    ev = [l.strip() for l in Path(a.eval_list).read_text().splitlines() if l.strip()]
    t = pd.DataFrame({"basin": ev})
    t[["n_obs_train", "n_obs_ow"]] = [flags(b) for b in t.basin]
    t["eligible"] = t.n_obs_train >= MIN_OBS
    t["scored"] = t.n_obs_ow >= MIN_OBS

    fo = pd.read_csv(a.folds)
    idc = "basin_id" if "basin_id" in fo.columns else fo.columns[0]
    fo = fo.set_index(idc)
    t["fold"] = t.basin.map(fo["Kfold_group"])
    if t.fold.isna().any():
        sys.exit(f"no Kfold_group for {t.loc[t.fold.isna(), 'basin'].tolist()} in {a.folds}")
    t["fold"] = t.fold.astype(int)

    elig = t.loc[t.eligible, "basin"].tolist()
    loo_targets = t.loc[t.eligible & t.scored, "basin"].tolist()
    short = t.loc[t.scored & ~t.eligible, "basin"].tolist()
    print(f"evaluation gauges {len(t)} | eligible {len(elig)} | scored (open-water) {int(t.scored.sum())} "
          f"| eligible & scored (LOO targets) {len(loo_targets)} | scored, not eligible {len(short)}")
    print("short-record (held-out targets of the all-eligible model):", [b.split('_')[1] for b in short])
    print("never scored, never trained on:", t.loc[~t.eligible & ~t.scored, "basin"].str.split("_").str[1].tolist())
    print("\nfold x (scored, eligible):")
    print(pd.crosstab(t.fold, [t.scored, t.eligible], margins=True).to_string())

    folds = []  # (scheme, fold_id, train, test)
    for b in loo_targets:
        folds.append(("loo", b.split("_")[1], [x for x in elig if x != b], [b]))
    folds.append(("alleligible", "all", elig, short))
    for k in sorted(t.fold.unique()):
        test = t.loc[t.fold == k, "basin"].tolist()
        train = [x for x in elig if x not in set(test)]
        folds.append(("spatial5", f"f{k:02d}", train, test))
    for s, fid, tr, te in folds:
        if not tr or not te:
            sys.exit(f"empty train or test list in {s} {fid}")
        if set(tr) & set(te):
            sys.exit(f"train/test overlap in {s} {fid}")
        if set(tr) - set(elig):
            sys.exit(f"ineligible gauge in train list {s} {fid}")
    n_ft = len(folds)
    print(f"\nfolds: loo {len(loo_targets)} + alleligible 1 + spatial5 "
          f"{sum(1 for f in folds if f[0] == 'spatial5')} = {n_ft} per base")

    if not a.write:
        print("dry run; --write to create lists and manifest")
        return

    repo = Path(".").resolve()
    for key in a.bases:
        if key not in BASES:
            sys.exit(f"unknown base {key}; known {list(BASES)}")
        d = repo / "runs" / BASES[key]
        if not (d / "model_epoch020.pt").exists():
            sys.exit(f"{d} has no model_epoch020.pt")
        if not (d / "train_data" / "train_data_scaler.yml").exists() and not list(d.glob("train_data/*scaler*")):
            print(f"WARNING: {d} has no train_data scaler -- nh-run finetune may fail for {key}; "
                  f"smoke-test this base first")
        print(f"base {key:<16} runs/{BASES[key]}")

    out = Path(a.outdir)
    t.to_csv(a.flags_out, index=False)
    rows = []
    for s, fid, tr, te in folds:
        sub = out / s
        for name, items in (("train", tr), ("val", tr), ("test", te)):
            write_list(sub / f"{name}_{fid}.txt", items)
        for key in a.bases:
            fold_name = f"{s}_{fid}"
            rows.append({"scheme": s, "fold_id": fid, "n_train": len(tr), "n_test": len(te),
                         "base_key": key, "base_run_dir": f"runs/{BASES[key]}",
                         "model_name": key, "fold_name": fold_name,
                         "train_file": f"{a.outdir}/{s}/train_{fid}.txt",
                         "val_file": f"{a.outdir}/{s}/val_{fid}.txt",
                         "test_file": f"{a.outdir}/{s}/test_{fid}.txt",
                         "run_name": f"finetune_{key}_{fold_name}"})
    man = pd.DataFrame(rows)
    if man.run_name.duplicated().any():
        sys.exit("duplicate run names")
    man.to_csv(a.manifest, index=False)
    print(f"\nwrote {a.flags_out}, lists under {a.outdir}/, manifest {a.manifest}: "
          f"{len(man)} rows ({n_ft} folds x {len(a.bases)} bases)")


if __name__ == "__main__":
    main()
