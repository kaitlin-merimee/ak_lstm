#!/usr/bin/env python
"""
make_lists_v3b.py -- apply the two corrections identified on 2026-09-24:

  1. EVAL SIDE: propagate the nb03 area/regulation exclusion flags
     (gauge_area_qc.parquet, eval_exclude == True) into the evaluation list.
     These were designed in nb03 cell H but never applied to maritime_eval_v2,
     so gauges whose delineated area exceeds the NWIS reported area by more
     than 100 percent -- and the two below-dam Bradley River sites -- are
     currently being scored on forcing averaged over the wrong polygon.

  2. DONOR SIDE: drop basins with zero discharge variance. sigma is the weight
     in the sigma-weighted masked NSE loss (floor eps = 0.1), so an all-zero
     record sits at maximum weight.

Reads  data/basin_lists/v3/*_v3.txt and data/spatial/gauge_area_qc.parquet
Writes data/basin_lists/v3b/*_v3b.txt, data/qc/eval_exclusions_v3b.csv
       and data/basin_lists/v3b/FILTER.txt

Nothing is overwritten: v3b lives beside v3.

    python src/make_lists_v3b.py --dry-run
    python src/make_lists_v3b.py
"""

import argparse
import os
import sys

import pandas as pd

REPO = "/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm"

DONOR_LISTS = ["donors_train", "donors_val", "donors_train_fc", "donors_val_fc"]
EVAL_LIST = "maritime_eval"


def read_list(p):
    with open(p) as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--zero-std-threshold", type=float, default=0.0,
                    help="drop donors with q_std <= this (default 0.0, i.e. exactly zero)")
    ap.add_argument("--max-pct-diff", type=float, default=None,
                    help="additionally drop eval gauges with |pct_diff| above this "
                         "(sensitivity test; default None = use nb03 flags only)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    v3 = os.path.join(args.repo, "data", "basin_lists", "v3")
    out = os.path.join(args.repo, "data", "basin_lists", "v3b")
    qc_dir = os.path.join(args.repo, "data", "qc")

    # ---------------------------------------------------------- eval side
    qc_path = os.path.join(args.repo, "data", "spatial", "gauge_area_qc.parquet")
    g = pd.read_parquet(qc_path)
    g["usgs_site_no"] = g["usgs_site_no"].astype(str)
    g = g.drop_duplicates("usgs_site_no", keep="first")

    eval_path = os.path.join(v3, f"{EVAL_LIST}_v3.txt")
    if not os.path.exists(eval_path):
        sys.exit(f"missing {eval_path}")
    ev_ids = read_list(eval_path)
    site_of = {b: (b.split("_", 1)[1] if "_" in b else b) for b in ev_ids}

    flags = g.set_index("usgs_site_no")
    rows = []
    for bid, site in site_of.items():
        if site not in flags.index:
            rows.append({"basin": bid, "usgs_site_no": site, "station_nm": None,
                         "area_qc_flag": "no_qc_row", "pct_diff": None,
                         "drop": True, "reason": "no row in gauge_area_qc"})
            continue
        row = flags.loc[site]
        drop = bool(row.get("eval_exclude", False))
        reason = str(row.get("area_qc_flag", "")) if drop else ""
        if args.max_pct_diff is not None and not drop:
            pv = pd.to_numeric(pd.Series([row.get("pct_diff")]), errors="coerce").iloc[0]
            if pd.notna(pv) and abs(pv) > args.max_pct_diff:
                drop, reason = True, f"|pct_diff| > {args.max_pct_diff}"
        rows.append({"basin": bid, "usgs_site_no": site,
                     "station_nm": row.get("station_nm"),
                     "area_qc_flag": row.get("area_qc_flag"),
                     "pct_diff": row.get("pct_diff"),
                     "drop": drop, "reason": reason})

    ex = pd.DataFrame(rows)
    eval_keep = sorted(ex.loc[~ex["drop"], "basin"])

    print(f"eval: {len(ev_ids)} -> {len(eval_keep)} "
          f"({int(ex['drop'].sum())} dropped)")
    if ex["drop"].any():
        print(ex[ex["drop"]][["usgs_site_no", "station_nm", "area_qc_flag",
                              "pct_diff", "reason"]].to_string(index=False))

    # ------------------------------------------------------- donor side
    pool = pd.read_csv(os.path.join(qc_dir, "pool_qc.csv"))
    zero_std = set(pool.loc[pool["q_std"].le(args.zero_std_threshold), "basin"])
    print(f"\ndonors: {len(zero_std)} basins in pool_qc with "
          f"q_std <= {args.zero_std_threshold}")

    donor_out = {}
    for name in DONOR_LISTS:
        p = os.path.join(v3, f"{name}_v3.txt")
        if not os.path.exists(p):
            print(f"  (missing) {p}")
            continue
        ids = read_list(p)
        kept = [b for b in ids if b not in zero_std]
        donor_out[name] = kept
        dropped = sorted(set(ids) & zero_std)
        print(f"  {name:>18}: {len(ids)} -> {len(kept)}"
              + (f"   dropped: {dropped}" if dropped else ""))

    # ---------------------------------------------------------- checks
    problems = []
    ev_set = set(eval_keep)
    for name, ids in donor_out.items():
        if ev_set & set(ids):
            problems.append(f"{name} overlaps the eval list")
        if len(ids) != len(set(ids)):
            problems.append(f"{name} has duplicates")
    print("\nchecks: " + ("; ".join(problems) if problems else "passed"))

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return

    # ----------------------------------------------------------- write
    os.makedirs(out, exist_ok=True)
    for name, ids in donor_out.items():
        p = os.path.join(out, f"{name}_v3b.txt")
        open(p, "w").write("\n".join(ids) + "\n")
        print(f"wrote {p} ({len(ids)})")
    p = os.path.join(out, f"{EVAL_LIST}_v3b.txt")
    open(p, "w").write("\n".join(eval_keep) + "\n")
    print(f"wrote {p} ({len(eval_keep)})")

    ex.to_csv(os.path.join(qc_dir, "eval_exclusions_v3b.csv"), index=False)
    print(f"wrote {os.path.join(qc_dir, 'eval_exclusions_v3b.csv')}")

    with open(os.path.join(out, "FILTER.txt"), "w") as fh:
        fh.write("source: data/basin_lists/v3/*_v3.txt\n")
        fh.write("eval: dropped gauges with gauge_area_qc.eval_exclude == True\n")
        fh.write("      (nb03 cell H: pct_diff > +100% -> exclude_subfabric if "
                 "nwis_area < 3 km2 else exclude_placement_offset; "
                 "plus hard-coded regulated sites)\n")
        if args.max_pct_diff is not None:
            fh.write(f"      additionally |pct_diff| > {args.max_pct_diff}\n")
        fh.write(f"donors: dropped q_std <= {args.zero_std_threshold} "
                 f"(sigma is the loss weight, eps floor 0.1)\n")
        fh.write(f"eval {len(ev_ids)} -> {len(eval_keep)}\n")
    print(f"wrote {os.path.join(out, 'FILTER.txt')}")

    print("\nNext: regenerate configs against v3b "
          "(make_c3_configs.py MAP entries -> v3b/*_v3b.txt) and update "
          "MARITIME_LIST in src/eval_alaska.py (line ~36).")


if __name__ == "__main__":
    main()
