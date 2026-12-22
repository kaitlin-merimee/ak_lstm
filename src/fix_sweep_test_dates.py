#!/usr/bin/env python3
"""
fix_sweep_test_dates.py -- correct the leaked test_start_date in the 44 sweep runs.

The sweep configs inherited test_start_date: 01/10/1981 from the benchmark
template. Because those runs fine-tune on the target basin's own record through
2010, scoring from 1981 makes ~29 of 34 test years in-sample.

Training is unaffected -- only the evaluation window was wrong -- so this patches
the saved config in each run dir and you re-run nh-run evaluate. No retraining.

    python fix_sweep_test_dates.py                # dry run, shows what would change
    python fix_sweep_test_dates.py --apply        # rewrite the configs
    python fix_sweep_test_dates.py --apply --emit-eval eval_sweep.sh

The emitted shell script re-evaluates every patched run.
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

WRONG = "test_start_date: 01/10/1981"
RIGHT = "test_start_date: 01/10/2010"
GLOB = "runs/finetune_*sweep*/config.yml"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--apply", action="store_true", help="write changes")
    ap.add_argument("--emit-eval", default=None,
                    help="write a shell script that re-evaluates the patched runs")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    targets, skipped = [], []

    for cfg in sorted(repo.glob(GLOB)):
        text = cfg.read_text()
        if WRONG in text:
            targets.append(cfg)
        elif RIGHT in text:
            skipped.append((cfg, "already correct"))
        else:
            m = re.search(r"^test_start_date:.*$", text, re.M)
            skipped.append((cfg, f"unexpected: {m.group(0) if m else 'field absent'}"))

    print(f"configs needing the fix : {len(targets)}")
    print(f"configs skipped         : {len(skipped)}")
    for cfg, why in skipped[:10]:
        print(f"    {why:34s} {cfg.parent.name}")
    if len(skipped) > 10:
        print(f"    ... and {len(skipped) - 10} more")

    if not targets:
        print("\nnothing to do")
        return

    if not args.apply:
        print("\n-- dry run, nothing written. re-run with --apply")
        for cfg in targets[:5]:
            print(f"    would patch {cfg.parent.name}")
        if len(targets) > 5:
            print(f"    ... and {len(targets) - 5} more")
        return

    for cfg in targets:
        shutil.copy2(cfg, cfg.with_suffix(".yml.bak_1981"))
        cfg.write_text(cfg.read_text().replace(WRONG, RIGHT))
    print(f"\npatched {len(targets)} configs (originals kept as config.yml.bak_1981)")

    if args.emit_eval:
        lines = [
            "#!/bin/bash",
            "# re-evaluate the sweep runs after the test_start_date fix.",
            "# run from the repo root, inside the neuralhydrology env, ON A COMPUTE NODE.",
            "set -uo pipefail",
            "fail=0",
            "",
        ]
        for cfg in targets:
            run = cfg.parent
            lines += [
                f'R="runs/{run.name}"',
                'L=$(ls "$R"/model_epoch*.pt 2>/dev/null | sort | tail -1)',
                'if [[ -z "$L" ]]; then echo "NO CHECKPOINT $R"; fail=$((fail+1)); else',
                '  E=$(basename "$L" .pt | sed \'s/model_epoch//\')',
                '  rm -rf "$R/test"',
                '  nh-run evaluate --run-dir "$R" --epoch "$((10#$E))" --period test '
                '|| { echo "EVAL FAILED $R"; fail=$((fail+1)); }',
                "fi",
                "",
            ]
        lines += ['echo "failures: $fail"']
        out = Path(args.emit_eval)
        out.write_text("\n".join(lines))
        out.chmod(0o755)
        print(f"wrote {out} ({len(targets)} runs)")
        print("  the existing test/ dir is deleted per run so stale metrics can't linger")


if __name__ == "__main__":
    main()
