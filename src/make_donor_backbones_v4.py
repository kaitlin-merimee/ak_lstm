#!/usr/bin/env python
"""make_donor_backbones_v4.py -- backbone configs for the v4 donor study, built from the config of
the SUCCESSFUL statics_embed c3 run (not from a template).

Source: runs/abl_c3_statics_embed_2809_021525/config.yml  (finished 20 epochs, T0-scored, gate winner)
Writes configs/donor_v4/backbone_{full,fcast}_s{42,43,44}.yml. Each differs from the source only in:
  experiment_name, seed, (fcast) dynamic_inputs minus SWE + 4 soil layers,
  and the run-specific paths run_dir / img_log_dir / train_dir are removed so NeuralHydrology
  creates fresh ones. Periods (incl. validation WY2011-2015, monitoring only), loss, LR schedule,
  statics, embedding, epochs, basin files: unchanged.
Then gen_strat_configs.py turns each backbone into one config per pool (contract-checked).
"""
from pathlib import Path
import sys
from ruamel.yaml import YAML

REPO = Path('/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm')
SRC = REPO / 'runs' / 'abl_c3_statics_embed_2809_021525' / 'config.yml'
OUT = REPO / 'configs' / 'donor_v4'
SEEDS = [42, 43, 44]
NOT_FORECASTABLE = ['snow_depth_water_equivalent_mean', 'volumetric_soil_water_layer_1_mean',
                    'volumetric_soil_water_layer_2_mean', 'volumetric_soil_water_layer_3_mean',
                    'volumetric_soil_water_layer_4_mean']
DROP = ['run_dir', 'img_log_dir', 'train_dir']

y = YAML()
y.preserve_quotes = True
y.width = 4096
y.indent(mapping=2, sequence=4, offset=2)

# sanity: the source run really finished
if not (SRC.parent / 'model_epoch020.pt').exists():
    sys.exit(f'{SRC.parent} has no model_epoch020.pt — not a completed run, refusing to use it')
OUT.mkdir(parents=True, exist_ok=True)
for inputs in ['full', 'fcast']:
    for seed in SEEDS:
        cfg = y.load(SRC.read_text())
        for k in DROP:
            cfg.pop(k, None)
        cfg['seed'] = seed
        cfg['experiment_name'] = f'donorv4_{inputs}_s{seed}'
        if inputs == 'fcast':
            missing = [v for v in NOT_FORECASTABLE if v not in cfg['dynamic_inputs']]
            if missing:
                sys.exit(f'source config lacks {missing}')
            for v in NOT_FORECASTABLE:
                cfg['dynamic_inputs'].remove(v)
        p = OUT / f'backbone_{inputs}_s{seed}.yml'
        with open(p, 'w') as f:
            y.dump(cfg, f)
        print(f'wrote {p}  ({len(cfg["dynamic_inputs"])} dynamic inputs, seed {seed})')
