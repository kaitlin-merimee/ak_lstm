#!/usr/bin/env python
"""
make_forcing_clim_attrs.py — v12 §6.6  (rewrite)

Computes the same nine forcing-climatology features as
src/test_runoff_ratio_predictability.py:forcing_climatology(), generalized from
the AK-only path to any Caravan subdataset, and writes them as
attributes_forcingclim_<sub>.csv so NeuralHydrology picks them up.

Path convention is NH's own, from load_caravan_timeseries:
    subdataset = basin.split('_')[0]
    timeseries/csv/<subdataset>/<basin>.csv
so `akmaritime_15008000` resolves to timeseries/csv/akmaritime/ — the directory
the models actually train on, NOT ak_maritime/.

Feature names match the originals exactly (p_mean_f, aridity_f, ...) so the
attribute set is the one behind the LOO R^2 0.31 result.

  python make_forcing_clim_attrs.py --inspect
  python make_forcing_clim_attrs.py --limit 300
  python make_forcing_clim_attrs.py
"""

import argparse, sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

CARAVAN = Path('/uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN/caravan_unified')
TS_ROOT   = CARAVAN / 'timeseries/csv'
ATTR_ROOT = CARAVAN / 'attributes'
REPO = Path('.')

BASIN_LISTS = [
    'data/basin_lists/donors_train.txt',
    'data/basin_lists/donors_val.txt',
    'data/basin_lists/maritime_eval_v2.txt',
]
CLIM_START, CLIM_END = '1981-10-01', '2010-09-30'   # as in the original
OUT_PREFIX = 'attributes_forcingclim'
MIN_DAYS = 365 * 5

# The AK extension uses an _ERA5_LAND suffix for PET; other subdatasets use the
# plain Caravan name. Order matters — first match wins.
P_COLS   = ['total_precipitation_sum']
T_COLS   = ['temperature_2m_mean']
PET_COLS = ['potential_evaporation_sum_ERA5_LAND', 'potential_evaporation_sum']
SWE_COLS = ['snow_depth_water_equivalent_mean']


def pick(df, cands):
    for c in cands:
        if c in df.columns:
            return c
    return None


def ts_path(basin):
    """NH's rule, verbatim."""
    return TS_ROOT / basin.split('_')[0] / f'{basin}.csv'


def features_for(basin):
    f = ts_path(basin)
    if not f.exists():
        return None, 'no file'
    try:
        d = pd.read_csv(f, parse_dates=['date']).set_index('date')
    except Exception as e:
        return None, f'read error: {type(e).__name__}'
    d = d.loc[CLIM_START:CLIM_END]
    if len(d) < MIN_DAYS:
        return None, f'<{MIN_DAYS} days in climatology window'

    pc, tc = pick(d, P_COLS), pick(d, T_COLS)
    if pc is None or tc is None:
        return None, 'missing precip or temp column'
    petc, swec = pick(d, PET_COLS), pick(d, SWE_COLS)

    p, t = d[pc].clip(lower=0), d[tc]
    monthly = p.groupby(p.index.month).mean()

    r = {
        'p_mean_f':         p.mean(),
        't_mean_f':         t.mean(),
        'frac_p_frozen_f':  p[t < 0].sum() / max(p.sum(), 1e-9),
        'frac_days_sub0_f': (t < 0).mean(),
        'p_seasonality_f':  (monthly - monthly.mean()).abs().sum()
                            / max(monthly.sum(), 1e-9),
    }
    if petc is not None:
        pet = d[petc].abs()
        r['pet_mean_f'] = pet.mean()
        r['aridity_f']  = pet.sum() / max(p.sum(), 1e-9)
    else:
        r['pet_mean_f'] = np.nan
        r['aridity_f']  = np.nan
    if swec is not None:
        swe = d[swec].clip(lower=0)
        r['swe_mean_f']       = swe.mean()
        r['swe_max_over_p_f'] = swe.max() / max(p.mean(), 1e-9)
    else:
        r['swe_mean_f'] = np.nan
        r['swe_max_over_p_f'] = np.nan

    r['_pet_col'] = petc or 'NONE'
    r['_swe_col'] = swec or 'NONE'
    return r, None


def read_lists():
    ids, seen = [], set()
    for f in BASIN_LISTS:
        p = REPO / f
        if not p.exists():
            print(f'  MISSING {f}'); continue
        got = [l.strip() for l in p.read_text().split('\n') if l.strip()]
        print(f'  {f}: {len(got)}')
        for g in got:
            if g not in seen:            # full id, never digits
                seen.add(g); ids.append(g)
    print(f'  unique basins: {len(ids)}')
    subs = pd.Series([b.split('_')[0] for b in ids]).value_counts()
    print(f'  {len(subs)} subdatasets; top:')
    print(subs.head(12).to_string())
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inspect', action='store_true')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    print('basin lists:')
    basins = read_lists()

    if a.inspect:
        ak    = [b for b in basins if b.startswith('akmaritime')][:3]
        other = [b for b in basins if not b.startswith('akmaritime')][:3]
        basins = ak + other
        print(f'\n--inspect on {basins}')
    elif a.limit:
        basins = basins[:a.limit]

    rows, failed = [], []
    for i, b in enumerate(basins):
        r, err = features_for(b)
        if r is None:
            failed.append((b, err))
        else:
            r['gauge_id'] = b
            r['_sub'] = b.split('_')[0]
            rows.append(r)
        if (i + 1) % 2000 == 0:
            print(f'  {i+1}/{len(basins)}  ok={len(rows)} failed={len(failed)}')

    print(f'\ncomputed {len(rows)}, failed {len(failed)}')
    for reason, n in Counter(e for _, e in failed).most_common(6):
        print(f'  {n:6d}  {reason}')
    for b, e in failed[:3]:
        print(f'    e.g. {b}: {e}')
    if not rows:
        sys.exit('nothing computed')

    out = pd.DataFrame(rows)
    feat_cols = [c for c in out.columns if c.endswith('_f')]
    print(f'\n{len(feat_cols)} features: {feat_cols}')
    print(out[feat_cols].describe().T.round(4).to_string())

    print('\nPET column used:'); print(out['_pet_col'].value_counts().to_string())
    print('SWE column used:');   print(out['_swe_col'].value_counts().to_string())

    nan = out[feat_cols].isna().mean()
    bad = nan[nan > 0.02]
    if len(bad):
        print('\nWARNING: >2% NaN — NH normalizes these badly, and a feature the')
        print('donors lack but AK has is worse than useless:')
        print(bad.round(3).to_string())

    ak_rows = out[out['_sub'] == 'akmaritime']
    print(f'\nAK basins covered: {len(ak_rows)}')

    if a.inspect:
        print('\n--inspect: nothing written')
        print(out[['gauge_id'] + feat_cols].round(4).to_string())
        return

    print('\nwriting:')
    for sub, g in out.groupby('_sub'):
        dest = ATTR_ROOT / sub
        if not dest.is_dir():
            print(f'  SKIP {sub}: {dest} missing'); continue
        p = dest / f'{OUT_PREFIX}_{sub}.csv'
        g[['gauge_id'] + feat_cols].to_csv(p, index=False)
        print(f'  {p}  ({len(g)})')

    print('\nadd to static_attributes:')
    for c in feat_cols:
        print(f'  - {c}')


if __name__ == '__main__':
    main()
