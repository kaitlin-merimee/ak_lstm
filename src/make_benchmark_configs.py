"""Generate phase-1 benchmark configs for ak_lstm.

Grid (single seed 42, MSE loss, everything else held constant):
    CudaLSTM: hidden {256, 1024, 2048} x weight_decay {1e-5, 1e-4}   -> 6 runs
    EA-LSTM:  hidden 1024, weight_decay 1e-5                          -> 1 run

Weight decay is NOT a NeuralHydrology config key — it is applied by train_custom.py
(CLI arg) and recorded here only in the run manifest, so configs stay vanilla-NH.

Run from the repo root (or paste into a nb08 cell):
    python src/make_benchmark_configs.py
Outputs: configs/bench_*.yml + configs/phase1_manifest.txt (one line per SLURM array task:
"<config_path> <weight_decay>").
"""
from pathlib import Path
import json

REPO = Path('/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm')
DATA_DIR = '/uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN/caravan_unified'
CFG_DIR = REPO / 'configs'
RUN_DIR = REPO / 'runs'
CFG_DIR.mkdir(exist_ok=True)

# Finalized by nb07 §2b — fail loudly if it hasn't been run.
dynamic_inputs = json.loads((REPO / 'data' / 'qc' / 'dynamic_input_intersection.json').read_text())

# Curated HydroATLAS-only statics (must match nb07 §2c verified list).
STATICS = [
    'ele_mt_sav', 'slp_dg_sav',
    'cly_pc_sav', 'snd_pc_sav', 'slt_pc_sav', 'soc_th_sav', 'kar_pc_sse',
    'for_pc_sse', 'crp_pc_sse', 'urb_pc_sse', 'lka_pc_sse', 'inu_pc_slt',
    'gla_pc_sse', 'prm_pc_sse', 'snw_pc_syr', 'gwt_cm_sav',
    'pre_mm_syr', 'pet_mm_syr', 'ari_ix_sav', 'cmi_ix_syr', 'tmp_dc_syr', 'run_mm_syr',
    'swc_pc_syr',
]

BASE = {
    'head': 'regression',
    'output_activation': 'linear',
    'initial_forget_bias': 3,
    'output_dropout': 0.4,            # held constant; regularization axis = weight decay
    'optimizer': 'Adam',
    'loss': 'MSE',                    # proven stable; Huber/weighted-MSE = phase-2 ablation
    'epochs': 20,                     # benchmark rank-ordering, compressed schedule (48h wall)
    'learning_rate': {0: 1e-3, 8: 5e-4, 15: 1e-4},
    'batch_size': 256,
    'clip_gradient_norm': 1.0,
    'seq_length': 365,
    'predict_last_n': 1,
    'validate_every': 1,
    'validate_n_random_basins': 256,  # 10 is too noisy for model selection on this pool
    'cache_validation_data': True,
    'metrics': ['NSE', 'MSE', 'KGE', 'Alpha-NSE', 'Beta-NSE'],
    'device': 'cuda:0',
    'num_workers': 16,
    'seed': 42,
    'dataset': 'caravan',
    'data_dir': DATA_DIR,
    'train_basin_file': str(REPO / 'data/basin_lists/donors_train.txt'),
    'validation_basin_file': str(REPO / 'data/basin_lists/donors_val.txt'),
    'test_basin_file': str(REPO / 'data/basin_lists/maritime_eval.txt'),
    'train_start_date': '01/10/1981', 'train_end_date': '30/09/2010',
    'validation_start_date': '01/10/2010', 'validation_end_date': '30/09/2015',
    'test_start_date': '01/10/1981', 'test_end_date': '30/09/2015',
    'dynamic_inputs': dynamic_inputs,
    'static_attributes': STATICS,
    'target_variables': ['streamflow'],
    'clip_targets_to_zero': ['streamflow'],
    'save_weights_every': 1,          # cheap insurance for checkpoint-resume if 48h wall hits
}


def yml(d, indent=0):
    out = []
    for k, v in d.items():
        pad = '  ' * indent
        if isinstance(v, dict):
            out.append(f'{pad}{k}:')
            out.append(yml(v, indent + 1))
        elif isinstance(v, list):
            out.append(f'{pad}{k}:')
            out.extend(f'{pad}  - {i}' for i in v)
        else:
            out.append(f'{pad}{k}: {v}')
    return '\n'.join(out)


runs = []
for hidden in (256, 1024, 2048):
    for wd in (1e-5, 1e-4):
        runs.append(dict(model='cudalstm', hidden_size=hidden, wd=wd))
runs.append(dict(model='ealstm', hidden_size=1024, wd=1e-5))

manifest = []
for r in runs:
    name = f"bench_{r['model']}_h{r['hidden_size']}_wd{r['wd']:.0e}".replace('-0', '')
    cfg = dict(BASE)
    cfg.update({'experiment_name': name, 'model': r['model'],
                'hidden_size': r['hidden_size'], 'run_dir': str(RUN_DIR)})
    path = CFG_DIR / f'{name}.yml'
    path.write_text(yml(cfg) + '\n')
    manifest.append(f"{path} {r['wd']}")
    print('wrote', path)

(CFG_DIR / 'phase1_manifest.txt').write_text('\n'.join(manifest) + '\n')
print(f"\nmanifest: {CFG_DIR / 'phase1_manifest.txt'}  ({len(manifest)} tasks)")
print('submit with: sbatch --array=1-%d%%3 slurm/bench_array.slurm' % len(manifest))
