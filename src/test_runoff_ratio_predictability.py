"""Is runoff ratio predictable from attributes available at an ungauged site?

Fits leave-one-out cross-validated models to predict observed runoff ratio from
HydroATLAS static attributes (and optionally forcing climatology), and compares
against a constant-prediction baseline. If no model beats predicting the median,
runoff ratio is not recoverable from available attributes -- which bounds what
any regionalization method can achieve on volume bias.

    python test_runoff_ratio_predictability.py

Writes figures/tables/runoff_ratio_predictability.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

REPO = Path('/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm')
ATTR = Path('/uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN/caravan_unified/'
            'attributes/akmaritime/attributes_hydroatlas_akmaritime.csv')
TS = Path('/uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN/caravan_unified/'
          'timeseries/csv/ak_maritime')
RR = REPO / 'data' / 'qc' / 'runoff_ratio.csv'
OUT = REPO / 'figures' / 'tables' / 'runoff_ratio_predictability.csv'

# The 23 statics the models actually train on.
MODEL_STATICS = ['ele_mt_sav', 'slp_dg_sav', 'cly_pc_sav', 'snd_pc_sav', 'slt_pc_sav',
                 'soc_th_sav', 'kar_pc_sse', 'for_pc_sse', 'crp_pc_sse', 'urb_pc_sse',
                 'lka_pc_sse', 'inu_pc_slt', 'gla_pc_sse', 'prm_pc_sse', 'snw_pc_syr',
                 'gwt_cm_sav', 'pre_mm_syr', 'pet_mm_syr', 'ari_ix_sav', 'cmi_ix_syr',
                 'tmp_dc_syr', 'run_mm_syr', 'swc_pc_syr']


def numeric_id(idx):
    return pd.Index(idx).astype(str).str.replace(r'\D', '', regex=True)


def forcing_climatology(basins):
    """Per-basin forcing summaries computable at an ungauged site."""
    rows = {}
    for b in basins:
        f = TS / f'ak_maritime_{b}.csv'
        if not f.exists():
            continue
        d = pd.read_csv(f, parse_dates=['date']).set_index('date').loc['1981-10-01':'2010-09-30']
        p, t = d['total_precipitation_sum'].clip(lower=0), d['temperature_2m_mean']
        pet = d['potential_evaporation_sum_ERA5_LAND'].abs()
        swe = d.get('snow_depth_water_equivalent_mean')
        r = {'p_mean_f': p.mean(), 't_mean_f': t.mean(), 'pet_mean_f': pet.mean(),
             'aridity_f': pet.sum() / max(p.sum(), 1e-9),
             'frac_p_frozen_f': p[t < 0].sum() / max(p.sum(), 1e-9),
             'frac_days_sub0_f': (t < 0).mean(),
             'p_seasonality_f': (p.groupby(p.index.month).mean()
                                 - p.groupby(p.index.month).mean().mean()).abs().sum()
                                / max(p.groupby(p.index.month).mean().sum(), 1e-9)}
        if swe is not None:
            r['swe_mean_f'] = swe.clip(lower=0).mean()
            r['swe_max_over_p_f'] = swe.clip(lower=0).max() / max(p.mean(), 1e-9)
        rows[b] = r
    return pd.DataFrame.from_dict(rows, orient='index')


def evaluate(X, y, name, results):
    """LOO-CV each model; report R^2 and MAE against a predict-the-median baseline."""
    loo = LeaveOneOut()
    base_mae = np.mean([abs(y.iloc[i] - np.median(np.delete(y.values, i)))
                        for i in range(len(y))])
    ss_tot = ((y - y.mean()) ** 2).sum()
    for label, mdl in (
            ('ridge', make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))),
            ('rf', RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=0)),
            ('gbm', HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                  max_leaf_nodes=7, l2_regularization=1.0,
                                                  random_state=0))):
        pred = cross_val_predict(mdl, X, y, cv=loo)
        r2 = 1 - ((y - pred) ** 2).sum() / ss_tot
        mae = np.mean(np.abs(y - pred))
        results.append({'features': name, 'model': label, 'n': len(y),
                        'n_features': X.shape[1], 'LOO_R2': round(r2, 3),
                        'LOO_MAE': round(mae, 3), 'baseline_MAE': round(base_mae, 3),
                        'beats_baseline': mae < base_mae,
                        'spearman': round(pd.Series(pred, index=y.index).corr(y, method='spearman'), 3)})


def main():
    rr = pd.read_csv(RR, index_col=0, dtype={0: str})
    rr.index = numeric_id(rr.index)
    y = rr['runoff_ratio']

    A = pd.read_csv(ATTR, index_col=0)
    A.index = numeric_id(A.index)
    A = A[~A.index.duplicated()]

    statics = A.reindex(y.index)[[c for c in MODEL_STATICS if c in A.columns]]
    statics = statics.loc[:, statics.std() > 0]           # drop constants (crp_pc_sse etc.)
    allnum = A.reindex(y.index).select_dtypes('number')
    allnum = allnum.loc[:, allnum.std() > 0]

    print(f'{len(y)} gauges | model statics: {statics.shape[1]} | all HydroATLAS: {allnum.shape[1]}')
    print(f'runoff ratio: median {y.median():.3f}  range {y.min():.3f}-{y.max():.3f}')

    forcing = forcing_climatology(y.index)
    both = statics.join(forcing, how='left')
    print(f'forcing features: {forcing.shape[1]} | combined: {both.shape[1]}')

    results = []
    for name, X in (('model_statics', statics),
                    ('all_hydroatlas', allnum),
                    ('forcing_only', forcing),
                    ('statics_plus_forcing', both)):
        X = X.dropna(axis=1, how='all')
        keep = X.dropna().index.intersection(y.index)
        if len(keep) < 20:
            print(f'skip {name}: only {len(keep)} complete rows')
            continue
        evaluate(X.loc[keep], y.loc[keep], name, results)

    R = pd.DataFrame(results)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT, index=False)
    print('\n' + R.to_string(index=False))
    print(f'\nwrote {OUT}')
    if not R.beats_baseline.any():
        print('\nNo feature set beats predicting the median. Runoff ratio is not '
              'recoverable from attributes available at an ungauged site.')
    else:
        print('\nSome configurations beat the baseline - inspect LOO_R2 before claiming '
              'predictability; a small positive R2 on n<60 is weak evidence.')


if __name__ == '__main__':
    main()
