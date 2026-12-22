#!/usr/bin/env python3
"""
patch_joint_configs.py — set the per-fold test list, then write the array manifest.

gen_strat_configs.py cannot vary test_basin_file (its contract check allows only
experiment_name / train_basin_file / validation_basin_file). Without this patch
every joint fold would inherit the backbone's test list — all 91 AK basins — and
each model would be evaluated on basins it trained on. That is the one failure
mode here that produces plausible-looking numbers, so this step is not optional.

Also writes configs/joint_array_manifest.txt as "<config_path> <weight_decay>",
the contract train_custom.py expects (same as configs/phase1_manifest.txt).

Usage:
    python src/patch_joint_configs.py --dry-run
    python src/patch_joint_configs.py
    python src/patch_joint_configs.py --config-dir configs/akonly \
        --out-manifest configs/akonly_array_manifest.txt
"""

import argparse
import re
import sys
from pathlib import Path

REPO = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm")
FOLD_RE = re.compile(r"(sp\d+f\d+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--config-dir", default="configs/joint")
    ap.add_argument("--test-dir", default="data/basin_lists/joint")
    ap.add_argument("--test-pattern", default="joint_{fold}_test.txt")
    ap.add_argument("--weight-decay", default="1e-5")
    ap.add_argument("--out-manifest", default="configs/joint_array_manifest.txt")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    repo = args.repo
    cfgs = sorted((repo / args.config_dir).glob("*.yml"))
    if not cfgs:
        sys.exit(f"no configs in {repo/args.config_dir} — run gen_strat_configs.py first")

    rows, problems = [], []
    for c in cfgs:
        mm = FOLD_RE.search(c.stem)
        if not mm:
            problems.append(f"{c.name}: no sp<k>f<n> fold token in the filename")
            continue
        fold = mm.group(1)
        test_p = repo / args.test_dir / args.test_pattern.format(fold=fold)
        if not test_p.exists():
            problems.append(f"{c.name}: test list not found: {test_p}")
            continue

        n_test = sum(1 for l in test_p.read_text().splitlines() if l.strip())
        text = c.read_text()

        # value-only substitution: the key must already exist (the contract check
        # rejects added/removed keys, so a missing key means the wrong backbone).
        new_text, n_sub = re.subn(
            r"^test_basin_file:.*$",
            f"test_basin_file: {test_p}",
            text,
            count=1,
            flags=re.MULTILINE,
        )
        if n_sub == 0:
            problems.append(f"{c.name}: no test_basin_file key to patch")
            continue

        # sanity: the fold's train list must not contain its own test basins
        train_m = re.search(r"^train_basin_file:\s*(\S+)", text, flags=re.MULTILINE)
        if train_m:
            tp = Path(train_m.group(1))
            if tp.exists():
                train = {l.strip() for l in tp.read_text().splitlines() if l.strip()}
                test = {l.strip() for l in test_p.read_text().splitlines() if l.strip()}
                overlap = train & test
                if overlap:
                    problems.append(
                        f"{c.name}: LEAK — {len(overlap)} test basins are in the "
                        f"train list, e.g. {sorted(overlap)[:3]}")
                    continue

        print(f"{c.name:<32} fold={fold}  test={n_test} basins  -> {test_p.name}")
        if not args.dry_run:
            c.write_text(new_text)
        rows.append(f"{c} {args.weight_decay}")

    if problems:
        print("\n!! problems:")
        for p in problems:
            print("   ", p)
        sys.exit("refusing to write the manifest while problems remain")

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return

    out = repo / args.out_manifest
    out.write_text("\n".join(rows) + "\n")
    print(f"\nwrote {out} ({len(rows)} tasks)")
    print("verify the test lists differ:")
    print(f"   grep -H test_basin_file {repo/args.config_dir}/*.yml")


if __name__ == "__main__":
    main()
