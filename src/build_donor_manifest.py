#!/usr/bin/env python
"""build_donor_manifest.py -- ordered training manifest for the v4 donor study + a smoke config.

Priority order (one line per model, "<config> <weight_decay>"):
  tier 1  fcast s42   all arms      (first complete picture, forecastable inputs)
  tier 2  full  s42   all arms
  tier 3  fcast s43, full s43
  tier 4  fcast s44, full s44
Within a tier: S0 first, then each pool immediately followed by its size-matched control, so every
pool-vs-control comparison completes together.

Also writes configs/donor_v4/smoke/strat_smoke.yml: a copy of the first config with epochs=1,
max_updates_per_epoch=200 and its own experiment_name -- run it first; the array waits on it.

Usage: python src/build_donor_manifest.py --wd <weight decay used by abl_c3_statics_embed>
"""
import argparse, sys
from pathlib import Path
import yaml
from ruamel.yaml import YAML

REPO = Path('/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm')
CFG = REPO / 'configs' / 'donor_v4'
POOL_MANIFEST = CFG / 'strat_manifest_final.txt'
TIERS = [['fcast_s42'], ['full_s42'], ['fcast_s43', 'full_s43'], ['fcast_s44', 'full_s44']]

ap = argparse.ArgumentParser()
ap.add_argument('--wd', required=True)
a = ap.parse_args()

pools = [ln.split()[0] for ln in POOL_MANIFEST.read_text().splitlines()
         if ln.strip() and not ln.startswith('#')]
ctrl = {p: c for c in pools if c.startswith('X_rand') for p in pools if c.endswith('_for_' + p)}
order = ['S0_global_all']
for p in pools:
    if p.startswith('X_rand') or p == 'S0_global_all':
        continue
    order.append(p)
    if p in ctrl:
        order.append(ctrl[p])
missing = set(pools) - set(order)
if missing:
    sys.exit(f'pools not placed in order: {sorted(missing)}')

lines, exps = [], set()
for tier in TIERS:
    for tag in tier:
        for p in order:
            f = CFG / tag / f'strat_{p}.yml'
            if not f.exists():
                sys.exit(f'missing config: {f}')
            c = yaml.safe_load(f.read_text())
            if c['experiment_name'] in exps:
                sys.exit(f'duplicate experiment_name {c["experiment_name"]}')
            exps.add(c['experiment_name'])
            lines.append(f'{f} {a.wd}')
out = CFG / 'train_manifest.txt'
out.write_text('\n'.join(lines) + '\n')
print(f'wrote {out}: {len(lines)} models ({len(order)} arms x {sum(len(t) for t in TIERS)} input/seed sets)')
for i, t in enumerate(TIERS, 1):
    n = len(order) * len(t)
    start = sum(len(order) * len(x) for x in TIERS[:i - 1]) + 1
    print(f'  tier {i} {"+".join(t):22s} lines {start}-{start + n - 1}')

# smoke config
y = YAML(); y.preserve_quotes = True; y.width = 4096; y.indent(mapping=2, sequence=4, offset=2)
first = Path(lines[0].split()[0])
c = y.load(first.read_text())
c['epochs'] = 1
c['max_updates_per_epoch'] = 200
c['experiment_name'] = 'donorv4_SMOKE'
sd = CFG / 'smoke'
sd.mkdir(exist_ok=True)
with open(sd / 'strat_smoke.yml', 'w') as f:
    y.dump(c, f)
(sd / 'smoke_manifest.txt').write_text(f'{sd / "strat_smoke.yml"} {a.wd}\n')
print(f'wrote {sd}/strat_smoke.yml (from {first.name}: 1 epoch x 200 updates) and smoke_manifest.txt')
