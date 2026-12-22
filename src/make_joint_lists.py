#!/usr/bin/env python3
"""
make_joint_lists.py — basin lists for joint training and the Alaska-only control.

Joint training trains ONE model on (global donors + all AK basins except the
held-out fold) and tests on the held-out fold. That is the alternative to
sequential fine-tuning: the model sees regional data during training instead of
after it, so it cannot overshoot on a single basin's short record.

Reuses the EXISTING sp5 fold definitions so the joint results are directly
comparable to the sp5 fine-tune results already collected. Fold membership is
recovered from the sp5 fine-tune configs rather than re-derived, so the splits
are identical by construction.

Writes:
  data/basin_lists/joint/joint_sp5f<k>_train.txt   donors + AK minus fold k
  data/basin_lists/joint/joint_sp5f<k>_test.txt    fold k only
  data/basin_lists/joint/akonly_sp5f<k>_train.txt  AK minus fold k
  configs/joint_manifest.txt                       name, train, val, test
  configs/akonly_manifest.txt

Usage:
    python src/make_joint_lists.py --discover      # show what it found, write nothing
    python src/make_joint_lists.py
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

import yaml

FOLD_RE = re.compile(r"_(sp\d+)(?:f)?(\d+)?_")


def read_list(p: Path):
    return [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]


def find_sp5_folds(repo: Path):
    """fold_key -> set of test basins, recovered from sp5 fine-tune configs."""
    folds = defaultdict(set)
    srcs = {}
    for d in sorted((repo / "runs").glob("finetune_*sp*")):
        cfg = d / "config.yml"
        if not cfg.exists():
            continue
        try:
            c = yaml.safe_load(cfg.read_text()) or {}
        except yaml.YAMLError:
            continue
        tb = c.get("test_basin_file")
        if not tb:
            continue
        tb = Path(str(tb).strip())
        if not tb.exists():
            continue
        # fold id from the run dir name: finetune_<base>_sp5_<foldid>_DDMM_HHMMSS
        mm = re.match(r"finetune_.+?_(sp\d+)_(.+?)_\d{4}_\d{6}$", d.name)
        if not mm:
            continue
        key = f"{mm.group(1)}_{mm.group(2)}"
        folds[key].update(read_list(tb))
        srcs.setdefault(key, str(tb))
    return folds, srcs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--donors", default="data/basin_lists/donors_train.txt")
    ap.add_argument("--donors-val", default="data/basin_lists/donors_val.txt")
    ap.add_argument("--ak", default="data/basin_lists/maritime_eval.txt")
    ap.add_argument("--discover", action="store_true")
    ap.add_argument("--oversample", type=int, default=1,
                    help="repeat each AK basin N times in the joint train list "
                         "(1 = no oversampling). AK is ~0.7%% of the pool at N=1.")
    args = ap.parse_args()

    repo = args.repo
    donors = read_list(repo / args.donors)
    ak = read_list(repo / args.ak)
    print(f"donors_train : {len(donors)}")
    print(f"maritime_eval: {len(ak)}")

    folds, srcs = find_sp5_folds(repo)
    if not folds:
        print("\n!! no sp5 fold definitions recovered from runs/finetune_*sp*/config.yml")
        print("   Point --repo at the repo root, or locate the fold lists with:")
        print("   ls data/basin_lists/ | grep -i sp")
        return

    print(f"\nrecovered {len(folds)} sp5 folds:")
    covered = set()
    for k in sorted(folds):
        print(f"   {k:<20} {len(folds[k]):>3} basins   <- {srcs[k]}")
        covered |= folds[k]

    # sanity: folds should partition the AK set
    akset = set(ak)
    print(f"\nunion of folds: {len(covered)}   AK set: {len(akset)}")
    if covered != akset:
        only_f = sorted(covered - akset)[:5]
        only_a = sorted(akset - covered)[:5]
        print(f"!! folds do not partition maritime_eval")
        if only_f:
            print(f"   in folds not in AK list: {only_f}")
        if only_a:
            print(f"   in AK list not in folds: {only_a}")
        print("   Resolve before training — an overlap means test basins leak into train.")

    if args.discover:
        print("\n--discover: nothing written")
        return

    outdir = repo / "data" / "basin_lists" / "joint"
    outdir.mkdir(parents=True, exist_ok=True)
    joint_rows, akonly_rows = [], []

    for k in sorted(folds):
        test = sorted(folds[k])
        rest = sorted(akset - folds[k])
        tag = k.replace("_", "")  # sp5_f1 -> sp5f1

        test_p = outdir / f"joint_{tag}_test.txt"
        test_p.write_text("\n".join(test) + "\n")

        joint_train = donors + rest * args.oversample
        jt_p = outdir / f"joint_{tag}_train.txt"
        jt_p.write_text("\n".join(joint_train) + "\n")

        ak_p = outdir / f"akonly_{tag}_train.txt"
        ak_p.write_text("\n".join(rest) + "\n")

        joint_rows.append(f"joint_{tag} {jt_p} {repo/args.donors_val} {test_p}")
        akonly_rows.append(f"akonly_{tag} {ak_p} {test_p} {test_p}")

        print(f"{tag}: train {len(joint_train)} (AK {len(rest)}x{args.oversample}), "
              f"test {len(test)}, akonly train {len(rest)}")

    (repo / "configs" / "joint_manifest.txt").write_text("\n".join(joint_rows) + "\n")
    (repo / "configs" / "akonly_manifest.txt").write_text("\n".join(akonly_rows) + "\n")
    print(f"\nwrote {outdir}/ and configs/joint_manifest.txt, configs/akonly_manifest.txt")
    print("\nNOTE: akonly uses the held-out fold as its own validation list — with "
          "~73 training basins there is nothing else to validate on. Treat those "
          "runs as a lower bound, not a tuned model.")


if __name__ == "__main__":
    main()
