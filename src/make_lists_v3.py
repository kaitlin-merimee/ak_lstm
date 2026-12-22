#!/usr/bin/env python
"""
make_lists_v3.py -- apply a management (regulation + irrigation) filter to the
generation-2 "clean" basin lists and write generation-3 lists.

Reads:  data/basin_lists/donors_{train,val}{,_fc}_clean.txt
        data/basin_lists/maritime_eval_v2.txt          (eval side, optional)
        <CARAVAN>/attributes/<sub>/attributes_hydroatlas_<sub>.csv

Writes: data/basin_lists/v3/donors_{train,val}{,_fc}_v3.txt
        data/basin_lists/v3/maritime_eval_v3.txt       (if the eval list exists)
        data/qc/management_filter_v3.csv               (every basin, every field, keep flag)
        data/qc/management_filter_v3_summary.csv       (per sub-dataset keep rates)

Nothing is overwritten in place: v3 lists live in their own directory and the
_clean lists are left exactly as they are.

Usage:
    python src/make_lists_v3.py                      # dor<10, ire<5, missing attrs kept
    python src/make_lists_v3.py --dor 5 --ire 2
    python src/make_lists_v3.py --drop-missing       # treat missing attributes as a drop
    python src/make_lists_v3.py --dry-run            # report only, write nothing
"""

import argparse
import glob
import os
import sys

import pandas as pd

REPO = "/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm"
CARAVAN = "/uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN/caravan_unified"

DONOR_LISTS = {
    "donors_train": "donors_train_clean.txt",
    "donors_val": "donors_val_clean.txt",
    "donors_train_fc": "donors_train_fc_clean.txt",
    "donors_val_fc": "donors_val_fc_clean.txt",
}
EVAL_LIST = "maritime_eval_v2.txt"

COLS = ["dor_pc_pva", "ire_pc_sse"]


def read_list(path):
    with open(path) as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def write_list(path, ids):
    with open(path, "w") as fh:
        for i in ids:
            fh.write(i + "\n")


def load_attributes(subs, caravan):
    """Return a DataFrame indexed by full basin id with the management columns.

    The Caravan layout is attributes/<sub>/attributes_hydroatlas_<sub>.csv, and
    the id column is the first column (usually 'gauge_id').
    """
    frames, missing_files = [], []
    for sub in subs:
        pattern = os.path.join(caravan, "attributes", sub, "attributes_hydroatlas_*.csv")
        found = glob.glob(pattern)
        if not found:
            missing_files.append(sub)
            continue
        df = pd.read_csv(found[0])
        idcol = "gauge_id" if "gauge_id" in df.columns else df.columns[0]
        have = [c for c in COLS if c in df.columns]
        if len(have) != len(COLS):
            missing_files.append(f"{sub} (columns: {have})")
            continue
        sl = df.set_index(idcol)[COLS].copy()
        sl["sub_dataset"] = sub
        frames.append(sl)
    if not frames:
        sys.exit("No attribute files found -- check the CARAVAN path.")
    A = pd.concat(frames)
    A = A[~A.index.duplicated(keep="first")]
    return A, missing_files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--caravan", default=CARAVAN)
    ap.add_argument("--dor", type=float, default=10.0,
                    help="keep basins with dor_pc_pva strictly below this (percent)")
    ap.add_argument("--ire", type=float, default=5.0,
                    help="keep basins with ire_pc_sse strictly below this (percent)")
    ap.add_argument("--drop-missing", action="store_true",
                    help="drop basins with no attribute row (default: keep them)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    lists_dir = os.path.join(args.repo, "data", "basin_lists")
    out_dir = os.path.join(lists_dir, "v3")
    qc_dir = os.path.join(args.repo, "data", "qc")

    # ---- gather every id we need to score -------------------------------
    sources = {}
    for name, fname in DONOR_LISTS.items():
        p = os.path.join(lists_dir, fname)
        if not os.path.exists(p):
            sys.exit(f"missing input list: {p}")
        sources[name] = read_list(p)

    eval_path = os.path.join(lists_dir, EVAL_LIST)
    if os.path.exists(eval_path):
        sources["maritime_eval"] = read_list(eval_path)
    else:
        print(f"note: {EVAL_LIST} not found -- eval list will not be filtered")

    all_ids = sorted({i for v in sources.values() for i in v})
    subs = sorted({i.split("_")[0] for i in all_ids})
    print(f"{len(all_ids)} unique basins across {len(sources)} lists, "
          f"{len(subs)} sub-datasets")

    # ---- attributes ------------------------------------------------------
    A, missing_files = load_attributes(subs, args.caravan)
    if missing_files:
        print("WARNING: no usable attribute file for: " + ", ".join(missing_files))

    tab = pd.DataFrame(index=pd.Index(all_ids, name="basin_id"))
    tab["sub_dataset"] = [i.split("_")[0] for i in all_ids]
    tab["dor_pc_pva"] = A["dor_pc_pva"].reindex(all_ids)
    tab["ire_pc_sse"] = A["ire_pc_sse"].reindex(all_ids)
    tab["attrs_missing"] = tab["dor_pc_pva"].isna() | tab["ire_pc_sse"].isna()

    fill = float("inf") if args.drop_missing else 0.0
    dor = tab["dor_pc_pva"].fillna(fill)
    ire = tab["ire_pc_sse"].fillna(fill)

    tab["fail_dor"] = dor >= args.dor
    tab["fail_ire"] = ire >= args.ire
    tab["keep"] = ~(tab["fail_dor"] | tab["fail_ire"])

    for name, ids in sources.items():
        tab[f"in_{name}"] = tab.index.isin(ids)

    n_missing = int(tab["attrs_missing"].sum())
    print(f"\nthresholds: dor_pc_pva < {args.dor}, ire_pc_sse < {args.ire}")
    print(f"missing attributes: {n_missing} "
          f"({'dropped' if args.drop_missing else 'kept'})")
    print(f"fail dor only : {int((tab['fail_dor'] & ~tab['fail_ire']).sum())}")
    print(f"fail ire only : {int((tab['fail_ire'] & ~tab['fail_dor']).sum())}")
    print(f"fail both     : {int((tab['fail_dor'] & tab['fail_ire']).sum())}")

    # ---- per sub-dataset keep rates -------------------------------------
    summary = (tab.groupby("sub_dataset")["keep"]
                 .agg(n="size", kept="sum")
                 .assign(dropped=lambda d: d["n"] - d["kept"],
                         keep_rate=lambda d: (d["kept"] / d["n"]).round(3))
                 .sort_values("n", ascending=False))
    print("\nper sub-dataset:")
    print(summary.to_string())

    # ---- per-list results ------------------------------------------------
    keep_set = set(tab.index[tab["keep"]])
    print("\nper list:")
    outputs = {}
    for name, ids in sources.items():
        kept = [i for i in ids if i in keep_set]
        outputs[name] = kept
        print(f"  {name:>18}: {len(ids):6d} -> {len(kept):6d} "
              f"({100 * (len(ids) - len(kept)) / max(len(ids), 1):.1f}% dropped)")

    # ---- sanity checks ---------------------------------------------------
    problems = []
    tr, va = set(outputs.get("donors_train", [])), set(outputs.get("donors_val", []))
    ev = set(outputs.get("maritime_eval", []))
    if ev:
        if tr & ev:
            problems.append(f"train n eval = {len(tr & ev)}")
        if va & ev:
            problems.append(f"val n eval = {len(va & ev)}")
    for name, kept in outputs.items():
        if len(kept) != len(set(kept)):
            problems.append(f"{name} has duplicates")
        if any((" " in i or "\t" in i) for i in kept):
            problems.append(f"{name} has whitespace in an id")
    ak_int = [i for i in outputs.get("donors_train", []) if i.startswith("akinterior")]
    print(f"\nakinterior donors retained: {len(ak_int)}")
    if problems:
        print("PROBLEMS: " + "; ".join(problems))
    else:
        print("checks passed: no duplicates, no whitespace, no train/val-eval overlap")

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return

    # ---- write -----------------------------------------------------------
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(qc_dir, exist_ok=True)

    for name, kept in outputs.items():
        suffix = "_v3.txt"
        fname = ("maritime_eval_v3.txt" if name == "maritime_eval"
                 else f"{name}{suffix}")
        p = os.path.join(out_dir, fname)
        write_list(p, kept)
        print(f"wrote {p} ({len(kept)})")

    qc_path = os.path.join(qc_dir, "management_filter_v3.csv")
    tab.to_csv(qc_path)
    summary.to_csv(os.path.join(qc_dir, "management_filter_v3_summary.csv"))
    print(f"wrote {qc_path}")
    print(f"wrote {os.path.join(qc_dir, 'management_filter_v3_summary.csv')}")

    with open(os.path.join(out_dir, "FILTER.txt"), "w") as fh:
        fh.write(f"dor_pc_pva < {args.dor}\n")
        fh.write(f"ire_pc_sse < {args.ire}\n")
        fh.write(f"missing attributes: {'dropped' if args.drop_missing else 'kept'}"
                 f" (n={n_missing})\n")
        fh.write("source: data/basin_lists/*_clean.txt (generation 2, leakage-filtered)\n")
    print(f"wrote {os.path.join(out_dir, 'FILTER.txt')}")


if __name__ == "__main__":
    main()
