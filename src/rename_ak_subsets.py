"""Fix NH Caravan subset-name incompatibility: NeuralHydrology splits basin IDs at the
FIRST underscore to find the subdataset directory, so 'ak_interior_15484000' resolves
to subset 'ak' -> FileNotFoundError. This script creates underscore-free aliases:

    ak_interior -> akinterior, ak_maritime -> akmaritime,
    ak_igage -> akigage, ak_prediction -> akprediction

Non-destructive: originals untouched. Timeseries = relative symlinks (no copies);
attributes = rewritten CSVs with gauge_id prefixes updated; basin lists rewritten
in place. Idempotent — safe to re-run (e.g., after re-running nb08_prep_runs.py,
which writes lists with the old names; re-run THIS script after THAT one).

Run on any node with filesystem access:  python src/rename_ak_subsets.py
"""
from pathlib import Path
import pandas as pd

GROUP = Path('/uufs/chpc.utah.edu/common/home/johnsonrc-group2')
UNIFIED = GROUP / 'CARAVAN' / 'caravan_unified'
LIST_DIR = GROUP / 'Meyer' / 'ak_lstm' / 'data' / 'basin_lists'
TS_ROOT, ATTR_ROOT = UNIFIED / 'timeseries' / 'csv', UNIFIED / 'attributes'

RENAME = {'ak_interior': 'akinterior', 'ak_maritime': 'akmaritime',
          'ak_igage': 'akigage', 'ak_prediction': 'akprediction'}

# --- 1. timeseries: relative symlinks with renamed filenames ---
for old, new in RENAME.items():
    src = TS_ROOT / old
    if not src.exists():
        print(f'timeseries/{old}: not present (ok for attribute-only subsets)')
        continue
    dst = TS_ROOT / new
    dst.mkdir(exist_ok=True)
    n = 0
    for f in sorted(src.glob('*.csv')):
        gid = f.stem[len(old) + 1:] if f.stem.startswith(old + '_') else f.stem
        link = dst / f'{new}_{gid}.csv'
        if not link.exists():
            link.symlink_to(Path('..') / old / f.name)
            n += 1
    print(f'timeseries/{new}: {n} new links ({sum(1 for _ in dst.glob("*.csv"))} total)')

# --- 2. attributes: rewrite CSVs with updated gauge_id prefix ---
for old, new in RENAME.items():
    src = ATTR_ROOT / old
    if not src.exists():
        print(f'attributes/{old}: MISSING — check'); continue
    dst = ATTR_ROOT / new
    dst.mkdir(exist_ok=True)
    for f in sorted(src.glob('*.csv')):
        if f.name.startswith('_qc'):
            continue  # provenance sidecars stay with the originals
        t = pd.read_csv(f, dtype=str)
        idc = next((c for c in t.columns if 'gauge_id' in c.lower()), t.columns[0])
        pref = t[idc].astype(str).str.startswith(old + '_')
        t.loc[pref, idc] = t.loc[pref, idc].str.replace(old + '_', new + '_', n=1, regex=False)
        t.loc[~pref, idc] = new + '_' + t.loc[~pref, idc].astype(str)  # unprefixed ids
        out = dst / f.name.replace(old, new)
        t.to_csv(out, index=False)
        print(f'attributes/{new}/{out.name}: {len(t)} rows '
              f'({pref.sum()} prefix-replaced, {(~pref).sum()} prefix-added)')

# --- 3. basin lists: rewrite names in place ---
for lst in sorted(LIST_DIR.glob('*.txt')):
    text = lst.read_text()
    for old, new in RENAME.items():
        text = text.replace(old + '_', new + '_')
    lst.write_text(text)
    print(f'rewrote {lst.name}')

# --- 4. verification: resolve one basin per renamed subset the way NH will ---
print('\n--- NH-style resolution check ---')
for new in RENAME.values():
    ts_dir, at_dir = TS_ROOT / new, ATTR_ROOT / new
    sample = sorted(ts_dir.glob('*.csv'))[:1] if ts_dir.exists() else []
    basin = sample[0].stem if sample else None
    subset_nh = basin.split('_')[0] if basin else new
    ok_ts = bool(sample) and sample[0].resolve().exists()
    ok_at = at_dir.exists() and any(at_dir.glob('*.csv'))
    print(f'{new:14s} basin={basin or "(attrs only)":30s} '
          f'NH-subset={subset_nh:14s} timeseries={"OK" if ok_ts or not sample else "FAIL"} '
          f'attributes={"OK" if ok_at else "FAIL"}')
print("\nDone. Re-run: python src/train_custom.py configs/smoke.yml --weight-decay 1e-5")
