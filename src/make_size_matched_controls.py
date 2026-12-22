#!/usr/bin/env python
"""Build size-matched random donor controls for the S4/S5/S6 similarity strategies.

Mirrors the R_rand_n<N>_for_<regime> convention already in
data/basin_lists/donor_strategies/: for each strategy, draw uniformly at random
from the global donor pool a train list of exactly the same length as the
strategy's train list, and a val list of exactly the same length as its val
list. Composition is the only thing that differs between a strategy and its
control, so any performance gap cannot be a pool-size effect.

Sizes are read from the strategy list files themselves, not from
strategy_summary.csv, so the control matches what will actually be trained on.

Writes (per strategy):
    data/basin_lists/donor_strategies/S_rand_n<N>_for_<tag>.txt
    data/basin_lists/donor_strategies/S_rand_n<N>_for_<tag>_val.txt
and a 3-column manifest for gen_strat_configs.py:
    configs/strat_s456_manifest.txt

Usage:
    python src/make_size_matched_controls.py --dry-run
    python src/make_size_matched_controls.py
"""

import argparse
from pathlib import Path

import numpy as np

REPO = Path('/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm')
LISTS = REPO / 'data' / 'basin_lists'
STRAT = LISTS / 'donor_strategies'
MANIFEST = REPO / 'configs' / 'strat_s456_manifest.txt'

# strategy stem -> (short tag for the control name, rng seed)
STRATEGIES = {
    'S4_kmeans_cluster':   ('kmeans', 456004),
    'S5_euclidean_topN':   ('euclidean', 456005),
    'S6_mahalanobis_topN': ('mahalanobis', 456006),
}


def read_list(path):
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true', help='report, write nothing')
    args = ap.parse_args()

    donors_train = read_list(LISTS / 'donors_train.txt')
    donors_val = read_list(LISTS / 'donors_val.txt')
    print(f'global pool: {len(donors_train)} train, {len(donors_val)} val')

    overlap = set(donors_train) & set(donors_val)
    if overlap:
        print(f'!! WARNING: {len(overlap)} basins in BOTH donors_train and donors_val')

    rows = []
    for stem, (tag, seed) in STRATEGIES.items():
        train_p, val_p = STRAT / f'{stem}.txt', STRAT / f'{stem}_val.txt'
        if not train_p.is_file() or not val_p.is_file():
            print(f'!! MISSING list for {stem} — skipping')
            continue

        s_train, s_val = read_list(train_p), read_list(val_p)

        # provenance check: a strategy pool must be a subset of the global pool
        stray = set(s_train) - set(donors_train)
        note = f'  {len(stray)} basins NOT in donors_train' if stray else '  subset ok'
        print(f'\n{stem}: {len(s_train)} train / {len(s_val)} val{note}')
        if stray:
            print(f'   examples: {sorted(stray)[:5]}')

        if len(s_train) > len(donors_train) or len(s_val) > len(donors_val):
            print('!! strategy larger than the global pool — cannot size-match')
            continue

        rng = np.random.default_rng(seed)
        c_train = sorted(rng.choice(donors_train, size=len(s_train), replace=False).tolist())
        c_val = sorted(rng.choice(donors_val, size=len(s_val), replace=False).tolist())

        name = f'S_rand_n{len(s_train)}_for_{tag}'
        out_train, out_val = STRAT / f'{name}.txt', STRAT / f'{name}_val.txt'

        shared = len(set(c_train) & set(s_train))
        print(f'  control {name}: {len(c_train)} train / {len(c_val)} val '
              f'({shared} shared with the strategy, {100*shared/len(s_train):.0f}%)')

        if not args.dry_run:
            out_train.write_text('\n'.join(c_train) + '\n')
            out_val.write_text('\n'.join(c_val) + '\n')

        rows.append((stem, train_p, val_p))
        rows.append((name, out_train, out_val))

    if not rows:
        print('\nnothing to write')
        return

    lines = ['# name                     train_list                          val_list']
    lines += [f'{n:<26} {t} {v}' for n, t, v in rows]
    text = '\n'.join(lines) + '\n'

    print(f'\n--- {MANIFEST.name} ({len(rows)} runs) ---')
    for n, _, _ in rows:
        print(f'  {n}')

    if args.dry_run:
        print('\n--dry-run: nothing written')
        return

    MANIFEST.write_text(text)
    print(f'\nwrote {MANIFEST}')


if __name__ == '__main__':
    main()
