#!/usr/bin/env python
"""Batch zero-shot Alaska evaluation for ak_lstm runs (nb10 logic, scriptified).

Evaluates trained NH runs on the 93 maritime gauges (CPU), computes NSE/KGE +
KGE components + climatology-benchmark columns, writes per-run
alaska_eval_metrics.csv and an incremental ranking CSV.

Resume-safe on three levels:
  1. runs with an existing alaska_eval_metrics.csv are skipped (--force overrides)
  2. runs with a saved test_results.p pickle skip NH re-evaluation entirely
  3. the ranking CSV is appended after every run, so partial batches persist

Usage:
    python src/eval_alaska.py                     # all bench_* runs
    python src/eval_alaska.py --glob 'strat_*'    # later: donor strategies
    python src/eval_alaska.py --glob 'bench_cudalstm_h256*' --force
"""

import argparse
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from neuralhydrology.evaluation import metrics as nh_metrics
from neuralhydrology.nh_run import eval_run

# ----------------------------------------------------------------------------- paths
REPO = Path('/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm')
RUNS = REPO / 'runs'
MARITIME_LIST = REPO / 'data' / 'basin_lists' / 'v4' / 'maritime_eval_v4.txt'
REGIME_LABELS = REPO / 'data' / 'qc' / 'akmaritime_regime_labels.csv'
RANKING_CSV = RUNS / 'alaska_eval_ranking.csv'

MIN_N = 365  # minimum jointly-valid obs days for metrics to count

# Excluded from every table, with reason. 15011880/15015595 are in
# maritime_eval.txt but in no spatial fold, so keeping them would give the
# zero-shot and fold-based results different denominators. 15019990's observed
# record is ~10x below every simulation and is treated as scale-wrong.
EXCLUDE_BASINS = {
    # VERIFY under v3: the fold-membership reason came from the c2 folds.
    # Re-check against the regenerated v3 spatial folds and drop these
    # entries if they are now members -- stale exclusions drift denominators.
    'akmaritime_15011880': 'record ends 1984; no data in the evaluation window',
    'akmaritime_15019990': 'regulated: Tyee Lake hydropower diversion; zero outflow 2013-2024',
}

# USGS publishes estimated, not measured, discharge under ice; Caravan does not
# carry the qualifier flags. Open-water metrics are reported alongside the
# all-season ones with an _ow suffix.
OPEN_WATER_MONTHS = (4, 5, 6, 7, 8, 9, 10)


def log(msg):
    print(f'[{datetime.now():%H:%M:%S}] {msg}', flush=True)


# ------------------------------------------------------------------- evaluation core
def latest_test_pickle(run_dir):
    """Return path to newest saved test results pickle, or None."""
    cands = sorted((run_dir / 'test').glob('model_epoch*/test_results.p')) \
        if (run_dir / 'test').exists() else []
    return cands[-1] if cands else None


def evaluate_run(run_dir, force_eval=False, keep_test_basins=False, gpu=-1):
    """Return NH results dict for run_dir, evaluating on the maritime gauges.

    Pickle-first: if a saved test_results.p exists, load it instead of
    re-running the ~70 min evaluation. Otherwise patch the run config to the
    maritime test set, eval on CPU, restore the config.
    """
    if not force_eval:
        pkl = latest_test_pickle(run_dir)
        if pkl is not None:
            log(f'  loading cached results: {pkl.relative_to(run_dir)}')
            with open(pkl, 'rb') as f:
                return pickle.load(f)

    cfg_path = run_dir / 'config.yml'
    orig = cfg_path.read_text()
    cfg = yaml.safe_load(orig)

    # Refuse to touch a run that is still training: patching config.yml under a
    # live job corrupts it, and a partial checkpoint is not a reportable model.
    ckpts = sorted(run_dir.glob('model_epoch*.pt'))
    last_epoch = int(ckpts[-1].stem.split('epoch')[-1]) if ckpts else 0
    if last_epoch < int(cfg.get('epochs', 0)):
        raise RuntimeError(f'incomplete: last checkpoint {last_epoch} < epochs '
                           f"{cfg.get('epochs')} - skipping (still training?)")

    # --- CONFIG PATCH: must match nb10 cell 2 exactly -------------------------
    # Verify these keys against your notebook before first use.
    if not keep_test_basins:
        cfg['test_basin_file'] = str(MARITIME_LIST)
    cfg['test_start_date'] = '01/10/2010'
    cfg['test_end_date'] = '30/09/2024'
    cfg['device'] = 'cpu' if gpu < 0 else f'cuda:{gpu}'
    # ---------------------------------------------------------------------------

    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    try:
        eval_run(run_dir=run_dir, period='test', gpu=gpu)
    finally:
        cfg_path.write_text(orig)  # always restore the real config

    pkl = latest_test_pickle(run_dir)
    if pkl is None:
        raise FileNotFoundError(f'no test_results.p produced under {run_dir}/test')
    with open(pkl, 'rb') as f:
        return pickle.load(f)


# ------------------------------------------------------------------------- metrics
def _kge_components(obs, sim):
    """KGE (Gupta 2009) + components. obs/sim: aligned 1-D numpy arrays, no NaNs."""
    if obs.std() == 0 or obs.mean() == 0:
        return np.nan, np.nan, np.nan, np.nan
    r = np.corrcoef(sim, obs)[0, 1]
    alpha = sim.std() / obs.std()
    beta = sim.mean() / obs.mean()
    kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    return kge, r, alpha, beta


def metrics_table(results, min_n=MIN_N, months=None):
    rows = []
    nan_row = dict(NSE=np.nan, KGE=np.nan, r=np.nan, alpha=np.nan, beta=np.nan,
                   NSE_clim=np.nan, dNSE_clim=np.nan, BSS_clim=np.nan)
    for basin, data in results.items():
        if basin in EXCLUDE_BASINS:
            continue
        freq = list(data.keys())[0]  # NH nests by frequency; first = daily
        xr_ds = data[freq]['xr']
        _k = next(k[:-4] for k in xr_ds.data_vars if k.endswith('_obs'))
        obs, sim = xr_ds[_k + '_obs'], xr_ds[_k + '_sim']
        if _k == 'streamflow_log':
            import json as _j, numpy as _np
            _eps = _j.load(open('data/transformed_targets/transformed_targets_c3.json'))['eps_mm_per_day']
            obs, sim = (_np.exp(obs) - _eps).clip(min=0), (_np.exp(sim) - _eps).clip(min=0)
        elif _k == 'streamflow_sqrt':
            obs, sim = obs.clip(min=0) ** 2, sim.clip(min=0) ** 2
        if 'time_step' in obs.dims:  # NH results are (date, time_step)
            obs = obs.isel(time_step=-1)
            sim = sim.isel(time_step=-1)

        df = pd.DataFrame({'obs': obs.to_pandas(), 'sim': sim.to_pandas()}).dropna()
        if months is not None:
            df = df[df.index.month.isin(months)]
        n = len(df)
        if n < min_n:
            rows.append({'basin': basin, 'n': n, **nan_row})
            continue

        # metrics and KGE components must see the same filtered series
        obs_m = xr.DataArray(df['obs'].values, dims='date', coords={'date': df.index})
        sim_m = xr.DataArray(df['sim'].values, dims='date', coords={'date': df.index})
        met = nh_metrics.calculate_metrics(obs_m, sim_m, metrics=['NSE', 'KGE'])
        _, r, alpha, beta = _kge_components(df['obs'].values, df['sim'].values)

        # day-of-year climatology benchmark (in-sample => deliberately strong baseline)
        clim = df['obs'].groupby(df.index.dayofyear).transform('mean')
        denom = ((df['obs'] - df['obs'].mean()) ** 2).sum()
        nse_clim = 1 - ((clim - df['obs']) ** 2).sum() / denom if denom > 0 else np.nan

        nse = met['NSE']
        d_nse = nse - nse_clim if np.isfinite(nse_clim) else np.nan
        bss = ((nse - nse_clim) / (1 - nse_clim)
               if np.isfinite(nse_clim) and nse_clim < 0.999 else np.nan)

        rows.append({'basin': basin, 'n': n, 'NSE': nse, 'KGE': met['KGE'],
                     'r': round(r, 4), 'alpha': round(alpha, 4), 'beta': round(beta, 4),
                     'NSE_clim': round(nse_clim, 4), 'dNSE_clim': round(d_nse, 4),
                     'BSS_clim': round(bss, 4)})
    return pd.DataFrame(rows).set_index('basin')


def summary_row(run_name, mt):
    row = {'run': run_name,
           'NSE_med': mt['NSE'].median(),
           'KGE_med': mt['KGE'].median(),
           'dNSE_med': mt['dNSE_clim'].median(),
           'frac_skill': (mt['NSE'] > 0).mean(),
           'frac_beats_clim': (mt['dNSE_clim'] > 0).mean(),
           'r_med': mt['r'].median(),
           'alpha_med': mt['alpha'].median(),
           'beta_med': mt['beta'].median(),
           'NSE_med_ow': mt['NSE_ow'].median() if 'NSE_ow' in mt else np.nan,
           'frac_beats_clim_ow': (mt['dNSE_clim_ow'] > 0).mean() if 'dNSE_clim_ow' in mt else np.nan}
    for reg in ('rain', 'snow', 'melt'):
        sub = mt[mt['regime'] == reg]
        row[f'NSE_{reg}'] = sub['NSE'].median()
        row[f'KGE_{reg}'] = sub['KGE'].median()
        row[f'dNSE_{reg}'] = sub['dNSE_clim'].median()
        row[f'beta_{reg}'] = sub['beta'].median()
    return row


def append_ranking(row, ranking_csv=None):
    """Append/replace this run's row in the ranking CSV (incremental persistence).

    Pass a per-task path when running in parallel: this is a read-modify-write
    on a single file, so concurrent tasks sharing one path will lose rows.
    """
    ranking_csv = Path(ranking_csv) if ranking_csv else RANKING_CSV
    if ranking_csv.exists():
        ranking = pd.read_csv(ranking_csv, index_col='run')
        ranking = ranking[ranking.index != row['run']]
        ranking = pd.concat([ranking, pd.DataFrame([row]).set_index('run')])
    else:
        ranking = pd.DataFrame([row]).set_index('run')
    ranking_csv.parent.mkdir(parents=True, exist_ok=True)
    ranking.sort_values('NSE_med', ascending=False).to_csv(ranking_csv)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--glob', default='bench_*', help="run-dir glob (default: bench_*)")
    ap.add_argument('--force', action='store_true',
                    help='re-score runs that already have alaska_eval_metrics.csv')
    ap.add_argument('--force-eval', action='store_true',
                    help='ignore cached test_results.p and re-run NH evaluation')
    ap.add_argument('--ranking', default=None,
                    help='ranking CSV path (use a per-task path when running an array)')
    ap.add_argument('--keep-test-basins', action='store_true',
                    help="score on the run's own test_basin_file instead of all 93 "
                         'maritime gauges; patch dates only. For fine-tune folds.')
    ap.add_argument('--gpu', type=int, default=-1,
                    help='GPU index for evaluation; -1 = CPU (default). '
                         'GPU cuts a 9-18 h eval to minutes but needs --gres=gpu:1 '
                         'and a GPU partition in the slurm wrapper.')
    args = ap.parse_args()

    regime_labels = pd.read_csv(REGIME_LABELS, index_col=0).iloc[:, 0]

    run_dirs = [rd for rd in sorted(RUNS.glob(args.glob)) if (rd / 'config.yml').exists()]
    log(f'{len(run_dirs)} run(s) match {args.glob!r}')

    failures = []
    for rd in run_dirs:
        out_csv = rd / 'alaska_eval_metrics.csv'
        if out_csv.exists() and not (args.force or args.force_eval):
            log(f'skip (done): {rd.name}')
            continue
        log(f'evaluating: {rd.name}')
        try:
            results = evaluate_run(rd, force_eval=args.force_eval,
                                   keep_test_basins=args.keep_test_basins,
                                   gpu=args.gpu)
            mt = metrics_table(results)
            mt['regime'] = regime_labels.reindex(mt.index)
            ow = metrics_table(results, months=OPEN_WATER_MONTHS)
            mt = mt.join(ow[['n', 'NSE', 'KGE', 'beta', 'dNSE_clim']].add_suffix('_ow'))
            mt.to_csv(out_csv)

            row = summary_row(rd.name, mt)
            append_ranking(row, args.ranking)
            log(f'  done: NSE={row["NSE_med"]:+.3f} KGE={row["KGE_med"]:+.3f} '
                f'dNSE={row["dNSE_med"]:+.3f} beta={row["beta_med"]:.2f}')
            log(f'  open-water: NSE={row["NSE_med_ow"]:+.3f} '
                f'frac_beats_clim={row["frac_beats_clim_ow"]:.3f}')
            for reg in ('melt', 'snow', 'rain'):
                log(f'    {reg:5s}: NSE {row[f"NSE_{reg}"]:+.3f} | '
                    f'dNSE {row[f"dNSE_{reg}"]:+.3f} | beta {row[f"beta_{reg}"]:.2f}')
        except Exception as e:
            log(f'  FAILED: {rd.name}: {e!r}')
            failures.append(rd.name)

    log('all done.')
    if RANKING_CSV.exists():
        log(f'ranking:\n{pd.read_csv(RANKING_CSV, index_col="run").round(3).to_string()}')
    if failures:
        log(f'FAILURES: {failures}')
        sys.exit(1)


if __name__ == '__main__':
    main()
