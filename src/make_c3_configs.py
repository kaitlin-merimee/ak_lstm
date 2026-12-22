#!/usr/bin/env python
"""
make_c3_configs.py -- derive generation-3 configs from the c2 configs by
repointing basin lists at data/basin_lists/v3/ and retagging run names.

Only these keys change:
    train_basin_file, validation_basin_file, test_basin_file, experiment_name

Everything else -- architecture, inputs, loss, LR schedule, periods, lookback --
is copied through byte-for-byte, so a c3 run differs from its c2 twin only in
the donor pool. Text substitution is used deliberately rather than a YAML
round-trip, which would reorder keys and strip comments.

Usage:
    python src/make_c3_configs.py --dry-run
    python src/make_c3_configs.py
    python src/make_c3_configs.py --exclude hub_v3 logq sqrtq
"""

import argparse
import os
import re
import shutil
import sys

REPO = "/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm"
LISTS = "data/basin_lists"

# old list basename -> new list basename
MAP = {
    "donors_train_clean.txt": "v3/donors_train_v3.txt",
    "donors_val_clean.txt": "v3/donors_val_v3.txt",
    "donors_train_fc_clean.txt": "v3/donors_train_fc_v3.txt",
    "donors_val_fc_clean.txt": "v3/donors_val_fc_v3.txt",
    "maritime_eval_v2.txt": "v3/maritime_eval_v3.txt",
    "maritime_eval.txt": "v3/maritime_eval_v3.txt",
    "maritime_eval_91.txt": "v3/maritime_eval_v3.txt",
}

# anything still matching these after substitution is a failure
STALE = re.compile(r"(donors_(train|val)(_fc)?(_clean)?\.txt|maritime_eval(_v2|_91)?\.txt)")

BASIN_KEYS = ("train_basin_file", "validation_basin_file", "test_basin_file")


def patch_text(text, repo):
    """Return (new_text, changes). Substitutes list paths and the run tag."""
    changes = []
    out_lines = []
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        key = stripped.split(":", 1)[0].strip() if ":" in stripped else ""

        if key in BASIN_KEYS:
            hit = None
            for old, new in MAP.items():
                # match the basename at a path boundary so donors_train_clean.txt
                # is not matched inside donors_train_fc_clean.txt
                if re.search(r"(^|/)" + re.escape(old) + r"\s*$", stripped):
                    hit = (old, new)
                    break
            if hit is None:
                # fall back to a looser search, reported so it can be eyeballed
                for old, new in sorted(MAP.items(), key=lambda kv: -len(kv[0])):
                    if old in stripped:
                        hit = (old, new)
                        break
            if hit:
                old, new = hit
                line = line.replace(old, new)
                changes.append(f"{key}: {old} -> {new}")

        elif key == "experiment_name":
            new_line = re.sub(r"\bc2\b", "c3", line)
            if new_line == line and "c2" in line:
                new_line = line.replace("c2", "c3")
            if new_line == line:
                # no c2 tag present -- prefix so the run dir is unambiguous
                k, v = line.split(":", 1)
                new_line = f"{k}: c3_{v.strip()}\n"
            if new_line != line:
                changes.append(f"experiment_name: {stripped} -> {new_line.strip()}")
                line = new_line

        out_lines.append(line)
    return "".join(out_lines), changes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--src", default="configs/c2")
    ap.add_argument("--dst", default="configs/c3")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="skip configs whose filename contains any of these")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src_root = os.path.join(args.repo, args.src)
    dst_root = os.path.join(args.repo, args.dst)
    if not os.path.isdir(src_root):
        sys.exit(f"no such directory: {src_root}")

    # verify the v3 lists exist before touching anything
    missing = [v for v in set(MAP.values())
               if not os.path.exists(os.path.join(args.repo, LISTS, v))]
    if missing:
        sys.exit("missing v3 lists: " + ", ".join(missing))

    ymls = []
    for dirpath, _, files in os.walk(src_root):
        for f in sorted(files):
            if f.endswith((".yml", ".yaml")):
                ymls.append(os.path.join(dirpath, f))

    print(f"{len(ymls)} configs under {args.src}")
    written, skipped, failures = 0, [], []

    for path in ymls:
        name = os.path.basename(path)
        if any(x in name for x in args.exclude):
            skipped.append(name)
            continue

        with open(path) as fh:
            text = fh.read()
        new_text, changes = patch_text(text, args.repo)

        # every config must end up with all three basin keys pointing at v3
        bad = []
        for line in new_text.splitlines():
            s = line.strip()
            k = s.split(":", 1)[0].strip() if ":" in s else ""
            if k in BASIN_KEYS and "/v3/" not in s:
                bad.append(s)
        leftover = [m.group(0) for m in STALE.finditer(new_text)
                    if "_v3.txt" not in m.group(0)]
        if bad or leftover:
            failures.append((name, bad, sorted(set(leftover))))
            continue

        rel = os.path.relpath(path, src_root)
        out_path = os.path.join(dst_root, rel).replace("_c2_", "_c3_")
        print(f"\n{rel}")
        for c in changes:
            print(f"    {c}")
        print(f"  -> {os.path.relpath(out_path, args.repo)}")

        if not args.dry_run:
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "w") as fh:
                fh.write(new_text)
            written += 1

    if skipped:
        print("\nskipped (--exclude): " + ", ".join(skipped))

    if failures:
        print("\nFAILED -- not written:")
        for name, bad, leftover in failures:
            print(f"  {name}")
            for b in bad:
                print(f"     basin key not on v3: {b}")
            if leftover:
                print(f"     stale list names: {leftover}")

    if args.dry_run:
        print("\n--dry-run: nothing written")
    else:
        print(f"\nwrote {written} configs to {args.dst}")
        if failures:
            print("fix the failures above and re-run before submitting anything")


if __name__ == "__main__":
    main()
