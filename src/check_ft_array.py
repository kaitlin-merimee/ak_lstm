#!/usr/bin/env python3
"""
check_ft_array.py — reconcile the Act-3 fine-tune array against what's on disk.

Ground truth is NOT sacct (log retention + the double-submission history make it
unreliable). Ground truth is: for every fold in configs/ft_array_manifest.txt,
does runs/finetune_<model>_<fold>_DDMM_HHMMSS/test/model_epoch*/test_results.p
exist?

Reports four buckets:
  DONE      — run dir + test_results.p present
  NO_PICKLE — run dir exists, evaluate never wrote a pickle (died in finetune or evaluate)
  MISSING   — no run dir at all (task never ran, or died before NH created the dir)
  DUPES     — more than one run dir for the same fold (the recurring double-submit)

Emits an sbatch --array spec for everything that isn't DONE. The array is
idempotent, so resubmitting the full range is safe; the spec just saves queue time.

Usage:
    python check_ft_array.py
    python check_ft_array.py --repo /path/to/ak_lstm --epoch 8
    python check_ft_array.py --show-names      # debug the manifest<->rundir name match
"""

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_REPO = Path(
    "/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm"
)
STAMP = re.compile(r"_\d{4}_\d{6}$")  # NH's DDMM_HHMMSS suffix


def fold_key(name: str) -> str:
    """Normalize a config stem or run-dir name to a model+fold key."""
    name = STAMP.sub("", name)
    for prefix in ("finetune_", "ft_", "config_"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name


def compress(nums):
    """[1,2,3,7,9,10] -> '1-3,7,9-10'"""
    nums = sorted(nums)
    if not nums:
        return ""
    out, start, prev = [], nums[0], nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
            continue
        out.append(f"{start}-{prev}" if start != prev else f"{start}")
        start = prev = n
    out.append(f"{start}-{prev}" if start != prev else f"{start}")
    return ",".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    ap.add_argument("--manifest", default="configs/ft_array_manifest.txt")
    ap.add_argument("--epoch", type=int, default=8,
                    help="expected final checkpoint epoch (default 8)")
    ap.add_argument("--show-names", action="store_true",
                    help="print manifest keys and run-dir keys to debug matching")
    args = ap.parse_args()

    repo = args.repo
    manifest = repo / args.manifest
    if not manifest.exists():
        sys.exit(f"manifest not found: {manifest}")

    # --- manifest: line N == array task N -------------------------------------
    tasks = {}  # task_id -> key
    for i, line in enumerate(manifest.read_text().splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        token = line.split()[0]           # first field = config path
        tasks[i] = fold_key(Path(token).stem)

    # --- disk -----------------------------------------------------------------
    runs = defaultdict(list)  # key -> [run dirs]
    for d in sorted((repo / "runs").glob("finetune_*")):
        if d.is_dir():
            runs[fold_key(d.name)].append(d)

    if args.show_names:
        print("manifest keys (first 5):", list(tasks.values())[:5])
        print("run-dir keys (first 5):", list(runs)[:5])
        print()

    def pickle_for(d: Path):
        exact = d / "test" / f"model_epoch{args.epoch:03d}" / "test_results.p"
        if exact.exists():
            return exact
        hits = sorted(d.glob("test/model_epoch*/test_results.p"))
        return hits[-1] if hits else None

    done, no_pickle, missing, dupes, off_epoch = [], [], [], [], []
    for tid, key in sorted(tasks.items()):
        dirs = runs.get(key, [])
        if not dirs:
            missing.append((tid, key))
            continue
        if len(dirs) > 1:
            dupes.append((tid, key, dirs))
        p = pickle_for(dirs[-1])
        if p is None:
            no_pickle.append((tid, key, dirs[-1]))
        else:
            done.append((tid, key, p))
            if f"model_epoch{args.epoch:03d}" not in str(p):
                off_epoch.append((key, p.parent.name))

    orphans = sorted(set(runs) - set(tasks.values()))

    # --- report ---------------------------------------------------------------
    n = len(tasks)
    print(f"manifest tasks     : {n}")
    print(f"DONE               : {len(done)}")
    print(f"NO_PICKLE          : {len(no_pickle)}")
    print(f"MISSING            : {len(missing)}")
    print(f"folds with dupes   : {len(dupes)}")
    print(f"orphan run dirs    : {len(orphans)}  (on disk, not in manifest)")

    if off_epoch:
        print(f"\n!! {len(off_epoch)} pickles are NOT at epoch {args.epoch:03d} "
              f"(undertrained — the pln90/pln365 trap):")
        for key, ep in off_epoch[:15]:
            print(f"   {key:<45} {ep}")

    if no_pickle:
        print("\nNO_PICKLE (run dir exists, evaluate produced nothing):")
        for tid, key, d in no_pickle[:20]:
            ck = sorted(d.glob("model_epoch*.pt"))
            last = ck[-1].name if ck else "no checkpoints"
            print(f"   task {tid:>3}  {key:<45} last={last}")
        if len(no_pickle) > 20:
            print(f"   ... and {len(no_pickle) - 20} more")

    if missing:
        print("\nMISSING (no run dir):")
        for tid, key in missing[:20]:
            print(f"   task {tid:>3}  {key}")
        if len(missing) > 20:
            print(f"   ... and {len(missing) - 20} more")

    if dupes:
        print("\nDUPES (dedupe before collect_finetune.py):")
        for tid, key, dirs in dupes[:10]:
            print(f"   {key}: {[d.name for d in dirs]}")

    if orphans:
        print("\nORPHANS (run dir with no manifest line — stale or misnamed):")
        for k in orphans[:10]:
            print(f"   {k}")

    # --- per-base breakdown (is one base failing systematically?) -------------
    by_base = defaultdict(lambda: [0, 0])
    for tid, key, _ in done:
        by_base[key.split("_loo_")[0].split("_sp")[0]][0] += 1
    for tid, key in missing:
        by_base[key.split("_loo_")[0].split("_sp")[0]][1] += 1
    for tid, key, _ in no_pickle:
        by_base[key.split("_loo_")[0].split("_sp")[0]][1] += 1
    if by_base:
        print("\nby base model (done / not-done):")
        for base, (d, nd) in sorted(by_base.items()):
            print(f"   {base:<20} {d:>4} / {nd:>4}")

    # --- resubmit spec --------------------------------------------------------
    todo = sorted([t for t, _ in missing] + [t for t, _, _ in no_pickle])
    if todo:
        print(f"\nresubmit ({len(todo)} tasks) — from a GRANITE login node:")
        print(f"   sbatch --array={compress(todo)}%20 slurm/finetune_array.slurm")
        print("   (idempotent: DONE folds are skipped even if you resubmit 1-293)")
    else:
        print("\nAll manifest folds have a pickle. Next: python src/collect_finetune.py")


if __name__ == "__main__":
    main()
