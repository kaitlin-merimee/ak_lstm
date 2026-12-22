#!/usr/bin/env python
"""
make_joint_v4.py — joint-training configs on the CURRENT clean lists.

Joint training = ONE model trained from scratch on
    (clean donor pool) + (train-eligible AK gauges NOT in spatial fold k)
and scored ONLY on the held-out fold-k gauges. Compared against the
sequential spatial-fold fine-tuning results, not LOO.

Everything is inherited from a VERIFIED-SUCCESSFUL base run's config.yml
(the locked statics_embed architecture). The ONLY keys changed are:
    train_basin_file, test_basin_file, experiment_name
(validation_basin_file is inherited unchanged: donor val, monitoring only).
A contract check refuses to write if anything else would differ.

Donor lists are read from the base config itself, so the joint runs use
exactly the pool the base trained on.

Usage (from repo root):
  python src/make_joint_v4.py --base-config runs/<base_run>/config.yml \
      --assignments <assignment_table.csv> --discover
  python src/make_joint_v4.py --base-config ... --assignments ... \
      --fold-col <col> --train-col <col> --scored-col <col>            # dry run
  python src/make_joint_v4.py ... --write                              # write files

Writes (with --write):
  data/basin_lists/joint_v4/joint_v4_sp5_<fold>_{train,test}.txt
  configs/joint_v4/joint_v4_sp5_<fold>.yml
  configs/joint_v4/manifest.txt            (one config path per line)
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

CHANGED_KEYS = {"train_basin_file", "test_basin_file", "experiment_name"}


def read_list(p):
    return [ln.strip() for ln in Path(p).read_text().splitlines() if ln.strip()]


def write_list(p, items):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(items) + "\n")


def truthy(s):
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin(["1", "true", "t", "yes", "y"])


def guess(cols, patterns):
    return [c for c in cols if any(re.search(p, c, re.I) for p in patterns)]


def build_id_map(ak_ids, known):
    """Map assignment-table IDs (may be bare USGS numbers) to dataset basin IDs."""
    known_set = set(known)
    by_suffix = {}
    for k in known:
        m = re.search(r"(\d{6,})$", k)
        if m:
            by_suffix.setdefault(m.group(1), []).append(k)
    out, missing, ambiguous = {}, [], []
    for raw in ak_ids:
        r = str(raw).strip()
        if r in known_set:
            out[raw] = r
            continue
        digits = re.sub(r"\D", "", r)
        if digits and digits.isdigit() and len(digits) < 8:
            digits = digits.zfill(8)          # USGS IDs lose leading zeros in CSVs
        hits = by_suffix.get(digits, [])
        if len(hits) == 1:
            out[raw] = hits[0]
        elif len(hits) > 1:
            ambiguous.append((raw, hits))
        else:
            missing.append(raw)
    return out, missing, ambiguous


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-config", required=True, type=Path)
    ap.add_argument("--assignments", required=True, type=Path,
                    help="v4 per-gauge assignment table (ID, spatial fold, eligibility flags)")
    ap.add_argument("--id-col")
    ap.add_argument("--fold-col", help="spatial 5-fold label column")
    ap.add_argument("--train-col", help="flag: gauge may enter TRAINING (ft-train-eligible)")
    ap.add_argument("--scored-col", help="flag: gauge is SCORED (goes in test lists)")
    ap.add_argument("--ak-pool", type=Path,
                    help="list of valid AK basin IDs for ID matching "
                         "(default: base config's test_basin_file)")
    ap.add_argument("--oversample", type=int, default=1,
                    help="repeat each AK training gauge N times (default 1 = none). "
                         "Only use >1 after confirming NH actually samples duplicates.")
    ap.add_argument("--tvt-prefix",
                    help="per-fold train/val/test flag columns, e.g. TVT_Flag_basinwise_fold. "
                         "If given, AK TRAINING gauges for fold k = rows whose <prefix><k> is in "
                         "--tvt-train-values (and --train-col is True), instead of 'not in fold k'.")
    ap.add_argument("--tvt-train-values", default="train",
                    help="comma list of TVT values that enter training (default: train; "
                         "use train,val to also train on the val gauges)")
    ap.add_argument("--tag", default="joint_v4")
    ap.add_argument("--discover", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    base = yaml.safe_load(a.base_config.read_text())
    tbl = pd.read_csv(a.assignments, dtype=str)
    cols = list(tbl.columns)

    if a.discover:
        print(f"base experiment_name : {base.get('experiment_name')}")
        for k in ("train_basin_file", "validation_basin_file", "test_basin_file",
                  "model", "epochs", "seed", "data_dir"):
            print(f"  {k:22s}: {base.get(k)}")
        print(f"\nassignments: {a.assignments}  ({len(tbl)} rows)")
        print("columns:", cols)
        print("  id candidates    :", guess(cols, [r"basin", r"gauge", r"site", r"^id$"]))
        print("  fold candidates  :", guess(cols, [r"fold", r"sp5", r"spatial"]))
        print("  train candidates :", guess(cols, [r"train", r"elig"]))
        print("  scored candidates:", guess(cols, [r"scor", r"eval"]))
        for c in guess(cols, [r"fold", r"sp5", r"spatial", r"train", r"elig", r"scor"]):
            print(f"\n  value counts for {c}:\n{tbl[c].value_counts(dropna=False).to_string()}")
        print("\nNext: rerun without --discover, passing --fold-col/--train-col/--scored-col.")
        return

    for need in ("fold_col", "train_col", "scored_col"):
        if not getattr(a, need):
            sys.exit(f"--{need.replace('_', '-')} required (run --discover first)")
    id_col = a.id_col or (guess(cols, [r"basin", r"gauge", r"site", r"^id$"]) or [None])[0]
    if id_col is None:
        sys.exit("could not guess ID column; pass --id-col")

    donors = read_list(base["train_basin_file"])
    ak_pool = read_list(a.ak_pool or base["test_basin_file"])
    idmap, missing, ambiguous = build_id_map(tbl[id_col].tolist(), ak_pool)
    if ambiguous:
        sys.exit(f"ambiguous ID matches: {ambiguous[:5]}")

    t = tbl.copy()
    t["_bid"] = t[id_col].map(idmap)
    t["_train"] = truthy(t[a.train_col])
    t["_scored"] = truthy(t[a.scored_col])
    def norm_fold(v):
        if pd.isna(v) or str(v).strip() in ("", "nan", "NaN"):
            return ""
        s = str(v).strip()
        try:
            f = float(s)
            return str(int(f)) if f.is_integer() else s
        except ValueError:
            return s
    t["_fold"] = t[a.fold_col].map(norm_fold)

    unmatched_needed = t[(t["_train"] | t["_scored"]) & t["_bid"].isna()]
    if len(unmatched_needed):
        sys.exit(f"{len(unmatched_needed)} train/scored gauges have no match in the AK pool, "
                 f"e.g. {unmatched_needed[id_col].tolist()[:5]} — pass --ak-pool")

    leak = set(donors) & set(t.loc[t["_bid"].notna(), "_bid"])
    if leak:
        sys.exit(f"{len(leak)} AK gauges already in the donor pool: {sorted(leak)[:5]}")

    folds = sorted(f for f in t.loc[t["_scored"], "_fold"].unique() if f)
    scored_no_fold = t[t["_scored"] & (t["_fold"] == "")]
    print(f"base     : {base.get('experiment_name')}")
    print(f"donors   : {len(donors)} ({base['train_basin_file']})")
    print(f"AK train-eligible: {int(t['_train'].sum())}   AK scored: {int(t['_scored'].sum())}")
    print(f"folds    : {folds}")
    if len(scored_no_fold):
        print(f"WARNING  : {len(scored_no_fold)} scored gauges have no fold and are never "
              f"held out: {scored_no_fold['_bid'].tolist()}")

    lists_dir = Path("data/basin_lists") / a.tag
    cfg_dir = Path("configs") / a.tag
    manifest = []
    print(f"\n{'fold':>8} {'AK train':>9} {'test':>5} {'train total':>12}")
    for f in folds:
        test = sorted(t.loc[t["_scored"] & (t["_fold"] == f), "_bid"])
        if a.tvt_prefix:
            col = f"{a.tvt_prefix}{f}"
            if col not in t.columns:
                sys.exit(f"TVT column {col} not found")
            ok = {v.strip() for v in a.tvt_train_values.split(",")}
            sel = t["_train"] & t[col].astype(str).str.strip().isin(ok)
            ak_train = sorted(t.loc[sel, "_bid"])
        else:
            ak_train = sorted(t.loc[t["_train"] & (t["_fold"] != f), "_bid"])
        assert not set(test) & set(ak_train), f"fold {f}: test gauge in train list"
        train = donors + ak_train * a.oversample
        name = f"{a.tag}_sp5_{f}"
        print(f"{f:>8} {len(ak_train):>9} {len(test):>5} {len(train):>12}")

        cfg = dict(base)
        tr_p = lists_dir / f"{name}_train.txt"
        te_p = lists_dir / f"{name}_test.txt"
        cfg["train_basin_file"] = str(tr_p)
        cfg["test_basin_file"] = str(te_p)
        cfg["experiment_name"] = name
        diff = {k for k in set(base) | set(cfg) if base.get(k) != cfg.get(k)}
        assert diff <= CHANGED_KEYS, f"contract violation: {diff - CHANGED_KEYS}"

        if a.write:
            write_list(tr_p, train)
            write_list(te_p, test)
            cfg_p = cfg_dir / f"{name}.yml"
            cfg_p.parent.mkdir(parents=True, exist_ok=True)
            cfg_p.write_text(yaml.safe_dump(cfg, sort_keys=False))
            manifest.append(str(cfg_p))

    if a.write:
        (cfg_dir / "manifest.txt").write_text("\n".join(manifest) + "\n")
        print(f"\nwrote {len(manifest)} configs -> {cfg_dir}/  (manifest.txt)")
    else:
        print("\nDRY RUN — nothing written. Add --write.")


if __name__ == "__main__":
    main()
