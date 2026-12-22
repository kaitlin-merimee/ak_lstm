#!/usr/bin/env python3
"""
audit_runs.py -- classify every run dir and optionally archive the broken ones.

Buckets each run in runs/ as:

  COMPLETE      final-epoch checkpoint present and test metrics written
  NO_EVAL       trained to the final epoch but never evaluated
  INCOMPLETE    no final-epoch checkpoint -- walltime-killed or crashed
  NO_CONFIG     no config.yml, can't be judged

"Final epoch" is read from each run's own config.yml, so 20-epoch benchmarks and
8- or 3-epoch fine-tunes are each judged against their own target. Intermediate
checkpoints were pruned on some runs, so only the final one is required.

    python audit_runs.py                      # report only
    python audit_runs.py --archive            # move INCOMPLETE to runs/_archive_incomplete_<date>/
    python audit_runs.py --archive --also-no-eval
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import shutil
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    sys.exit("pyyaml not available -- run inside the neuralhydrology env")


def epochs_of(run: Path):
    cfg = run / "config.yml"
    if not cfg.is_file():
        return None
    try:
        d = yaml.safe_load(cfg.read_text()) or {}
    except Exception:  # noqa: BLE001
        return None
    e = d.get("epochs")
    return int(e) if isinstance(e, (int, float, str)) and str(e).isdigit() else None


def classify(run: Path):
    ep = epochs_of(run)
    if ep is None:
        return "NO_CONFIG", None, None
    final = run / f"model_epoch{ep:03d}.pt"
    ckpts = sorted(run.glob("model_epoch*.pt"))
    reached = 0
    if ckpts:
        m = re.search(r"model_epoch(\d+)\.pt", ckpts[-1].name)
        reached = int(m.group(1)) if m else 0
    if not final.is_file():
        return "INCOMPLETE", ep, reached
    if not list(run.glob("test/model_epoch*/test_metrics.csv")):
        return "NO_EVAL", ep, reached
    return "COMPLETE", ep, reached


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--archive", action="store_true")
    ap.add_argument("--also-no-eval", action="store_true",
                    help="archive NO_EVAL runs too (default: leave them, they are recoverable)")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    runs_dir = repo / "runs"
    if not runs_dir.is_dir():
        sys.exit(f"no runs/ under {repo}")

    buckets: dict[str, list] = {"COMPLETE": [], "NO_EVAL": [], "INCOMPLETE": [], "NO_CONFIG": []}
    for run in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        if run.name.startswith("_archive"):
            continue
        state, ep, reached = classify(run)
        buckets[state].append((run, ep, reached))

    for state in ("COMPLETE", "NO_EVAL", "INCOMPLETE", "NO_CONFIG"):
        print(f"{state:12s} {len(buckets[state]):4d}")

    for state in ("INCOMPLETE", "NO_EVAL", "NO_CONFIG"):
        if not buckets[state]:
            continue
        print(f"\n--- {state} ---")
        for run, ep, reached in buckets[state]:
            detail = f"reached {reached}/{ep}" if ep else "no epochs field"
            print(f"    {run.name:62s} {detail}")

    if not args.archive:
        print("\n-- report only. re-run with --archive to move INCOMPLETE runs")
        return

    move = list(buckets["INCOMPLETE"])
    if args.also_no_eval:
        move += buckets["NO_EVAL"]
    if not move:
        print("\nnothing to archive")
        return

    dest = runs_dir / f"_archive_incomplete_{dt.date.today():%Y%m%d}"
    dest.mkdir(exist_ok=True)
    for run, _, _ in move:
        shutil.move(str(run), str(dest / run.name))
        print(f"    archived {run.name}")
    print(f"\nmoved {len(move)} runs to {dest.relative_to(repo)}")


if __name__ == "__main__":
    main()
