#!/usr/bin/env python
"""Rebuild runs/alaska_eval_ranking.csv from per-run alaska_eval_metrics.csv files.

The ranking becomes DERIVED rather than accumulated: a run appears iff its
alaska_eval_metrics.csv exists on disk right now. Deleting a run's test/ and
metrics CSV therefore removes it from the ranking automatically, which is what
the Aug-27 partial re-score assumed and the old append-only path did not do.

Safe to run any time. Writes nothing but the ranking CSV.

Usage:
    python src/rebuild_ranking.py                    # zero-shot families
    python src/rebuild_ranking.py --dry-run
    python src/rebuild_ranking.py --include 'joint_*' --include 'temporal_*'
    python src/rebuild_ranking.py --out runs/ranking_zeroshot.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from eval_alaska import RUNS, RANKING_CSV, summary_row

# Zero-shot / whole-model families. finetune_* is deliberately excluded: those
# are per-fold runs and belong in t3, not in a one-row-per-model ranking.
DEFAULT_INCLUDE = ['bench_*', 'strat_*', 'abl_*', 'temporal_*', 'joint_*', 'lookback_*']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--include', action='append', default=None,
                    help='run-dir glob to include (repeatable). Default: zero-shot families')
    ap.add_argument('--out', default=str(RANKING_CSV), help='output CSV path')
    ap.add_argument('--dry-run', action='store_true', help='print, do not write')
    args = ap.parse_args()

    includes = args.include or DEFAULT_INCLUDE

    seen, rows, missing = set(), [], []
    for pat in includes:
        for rd in sorted(RUNS.glob(pat)):
            if not rd.is_dir() or rd.name in seen:
                continue
            seen.add(rd.name)
            csv = rd / 'alaska_eval_metrics.csv'
            if not csv.is_file():
                missing.append(rd.name)
                continue
            mt = pd.read_csv(csv, index_col='basin')
            if 'regime' not in mt.columns:
                mt['regime'] = pd.NA
            rows.append(summary_row(rd.name, mt))

    if not rows:
        print('no per-run metrics CSVs found; nothing to write')
        return

    ranking = (pd.DataFrame(rows)
               .set_index('run')
               .sort_values('NSE_med', ascending=False))

    print(ranking.round(3).to_string())
    print(f'\n{len(rows)} run(s) with metrics; {len(missing)} matched but unevaluated')
    if missing:
        print('unevaluated: ' + ', '.join(missing))

    if args.dry_run:
        print('\n--dry-run: not written')
        return

    out = Path(args.out)
    ranking.to_csv(out)
    print(f'\nwrote {out} ({len(ranking)} rows)')


if __name__ == '__main__':
    main()
