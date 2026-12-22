"""nb08-prep — revised basin lists, dedupe, configs, smoke test.

Runs as a script (python src/nb08_prep_runs.py) or paste the # %% cells into a
notebook. Requires nb07's pool_qc.csv and dynamic_input_intersection.json.

Steps:
  1. Cross-dataset duplicate-gauge resolution (all subset pairs, 1 km, keep-priority
     CAMELS-family > LamaH > HYSETS > GRDC). Within-subset pairs are NOT dropped.
  2. Basin lists with SPLIT criteria:
       train: >=1825 valid target days in 1981-10-01..2010-09-30, not a duplicate
       val:   train-eligible AND >=365 valid days in 2010-10-01..2015-09-30
       maritime_eval: ak_maritime with >=365 valid days post-1980 (unchanged)
  3. Re-runs make_benchmark_configs.py (picks up the new lists automatically).
  4. Builds a smoke config: ~40 basins per subset, 1 epoch, for pipeline validation.
"""
# %% 0. setup
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree

GROUP = Path('/uufs/chpc.utah.edu/common/home/johnsonrc-group2')
REPO = GROUP / 'Meyer' / 'ak_lstm'
UNIFIED = GROUP / 'CARAVAN' / 'caravan_unified'
ATTR_ROOT = UNIFIED / 'attributes'
QC_DIR = REPO / 'data' / 'qc'
LIST_DIR = REPO / 'data' / 'basin_lists'
CFG_DIR = REPO / 'configs'

MIN_TRAIN_DAYS, MIN_VAL_DAYS = 5 * 365, 365
EXCLUDE_SUBSETS = {'ak_maritime', 'ak_igage', 'ak_prediction', 'alaska'}
# lower number = kept when a cross-dataset duplicate pair is found
PRIORITY = {'camels': 0, 'camelsaus': 0, 'camelsbr': 0, 'camelscl': 0, 'camelsgb': 0,
            'lamah': 1, 'lamahice': 1, 'hysets': 2, 'GRDC': 3}

qc = pd.read_csv(QC_DIR / 'pool_qc.csv')
if 'error' in qc.columns:
    n_err = qc['error'].notna().sum()
    print(f'{n_err} unreadable files excluded (see pool_qc.csv error column)')
    qc = qc[qc['error'].isna()]

# %% 1. cross-dataset dedupe (coordinates from attributes_other where available)
locs = []
for sub in sorted(p for p in ATTR_ROOT.iterdir() if p.is_dir()):
    if sub.name in EXCLUDE_SUBSETS:
        continue
    for f in sub.glob('attributes_other_*.csv'):
        t = pd.read_csv(f)
        latc = next((c for c in t.columns if c.lower() in ('gauge_lat', 'lat')), None)
        lonc = next((c for c in t.columns if c.lower() in ('gauge_lon', 'lon')), None)
        idc = next((c for c in t.columns if 'gauge_id' in c.lower()), t.columns[0])
        if latc and lonc:
            locs.append(t[[idc, latc, lonc]]
                        .rename(columns={idc: 'basin', latc: 'lat', lonc: 'lon'})
                        .assign(subset=sub.name))

drop_dups = set()
if locs:
    L = pd.concat(locs, ignore_index=True).dropna().reset_index(drop=True)
    xy = np.c_[L['lon'] * 111.32 * np.cos(np.deg2rad(L['lat'])), L['lat'] * 110.57]
    pairs = cKDTree(xy).query_pairs(r=1.0)
    records = []
    for i, j in pairs:
        a, b = L.iloc[i], L.iloc[j]
        if a['subset'] == b['subset']:
            continue  # distinct stations on the same river are legitimate
        pa, pb = PRIORITY.get(a['subset'], 9), PRIORITY.get(b['subset'], 9)
        if pa == pb:
            loser = max(a, b, key=lambda r: r['basin'])  # deterministic tie-break
        else:
            loser = a if pa > pb else b
        keeper = b if loser is a else a
        drop_dups.add(loser['basin'])
        records.append({'dropped': loser['basin'], 'dropped_subset': loser['subset'],
                        'kept': keeper['basin'], 'kept_subset': keeper['subset']})
    pd.DataFrame(records).to_csv(QC_DIR / 'cross_dataset_duplicates_dropped.csv', index=False)
    bysub = pd.Series([r['dropped_subset'] for r in records]).value_counts()
    print(f'cross-dataset duplicates dropped: {len(drop_dups)}')
    print(bysub.to_string())
else:
    print('WARNING: no coordinate tables found; dedupe skipped')

# %% 2. basin lists — split train/val criteria
pool = qc[~qc['subset'].isin(EXCLUDE_SUBSETS)].copy()
pool['is_duplicate'] = pool['basin'].isin(drop_dups)
pool['train_ok'] = (pool['n_valid_train'] >= MIN_TRAIN_DAYS) & ~pool['is_duplicate']
pool['val_ok'] = pool['train_ok'] & (pool['n_valid_val'] >= MIN_VAL_DAYS)
pool['drop_reason'] = np.select(
    [pool['is_duplicate'], pool['n_valid_train'] < MIN_TRAIN_DAYS],
    ['cross_dataset_duplicate', 'insufficient_train_coverage'], default='')

train_basins = sorted(pool.loc[pool['train_ok'], 'basin'])
val_basins = sorted(pool.loc[pool['val_ok'], 'basin'])
mar = qc[qc['subset'] == 'ak_maritime']
maritime_eval = sorted(mar.loc[(mar['n_valid_train'] + mar['n_valid_val']) >= 365, 'basin'])

(LIST_DIR / 'donors_train.txt').write_text('\n'.join(train_basins) + '\n')
(LIST_DIR / 'donors_val.txt').write_text('\n'.join(val_basins) + '\n')
(LIST_DIR / 'maritime_eval.txt').write_text('\n'.join(maritime_eval) + '\n')
pool.to_csv(QC_DIR / 'donor_filter_decisions.csv', index=False)

print(f'\ntrain basins: {len(train_basins)}   val basins: {len(val_basins)}   '
      f'maritime eval: {len(maritime_eval)}')
print(pool.groupby('subset')[['train_ok', 'val_ok']].sum().to_string())

# %% 3. regenerate configs against the new lists
subprocess.run([sys.executable, str(REPO / 'src' / 'make_benchmark_configs.py')], check=True)

# %% 4. smoke-test config (~40 basins/subset, 1 epoch — pipeline validation only)
rng = np.random.default_rng(42)
tr = pool[pool['train_ok']]
smoke_train = (tr.groupby('subset')['basin']
                 .apply(lambda s: s.sample(min(40, len(s)), random_state=42))
                 .sort_values().tolist())
smoke_val = sorted(set(smoke_train) & set(val_basins))[:100] or val_basins[:50]
(LIST_DIR / 'smoke_train.txt').write_text('\n'.join(sorted(smoke_train)) + '\n')
(LIST_DIR / 'smoke_val.txt').write_text('\n'.join(smoke_val) + '\n')

base_yml = CFG_DIR / 'bench_cudalstm_h256_wd1e-05.yml'
if not base_yml.exists():  # tolerate name-format drift from the generator
    base_yml = sorted(CFG_DIR.glob('bench_cudalstm_h256*.yml'))[0]
cfg = yaml.safe_load(base_yml.read_text())
cfg.update({
    'experiment_name': 'smoke_pipeline',
    'epochs': 1,
    'learning_rate': {0: 1e-3},
    'validate_n_random_basins': 8,
    'train_basin_file': str(LIST_DIR / 'smoke_train.txt'),
    'validation_basin_file': str(LIST_DIR / 'smoke_val.txt'),
})
(CFG_DIR / 'smoke.yml').write_text(yaml.safe_dump(cfg, sort_keys=False))
print(f'\nsmoke config: {CFG_DIR / "smoke.yml"}  '
      f'({len(smoke_train)} train / {len(smoke_val)} val basins, 1 epoch)')
print('\nNEXT:')
print('  1. salloc smoke test (see runbook) -> python src/train_custom.py configs/smoke.yml --weight-decay 1e-5')
print('  2. mkdir -p slurm/logs && sbatch --array=1-7%3 slurm/bench_array.slurm')
