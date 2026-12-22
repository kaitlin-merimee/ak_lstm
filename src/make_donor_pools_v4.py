#!/usr/bin/env python
"""make_donor_pools_v4.py -- regenerate every donor-strategy pool on the clean v3b donor pool.

Same rules as notebooks/09_donor_selection_strategies.ipynb (cell numbers in brackets); the only
change is the population they are drawn FROM: data/basin_lists/v3b/donors_train_v3b.txt
(37 in-domain duplicates removed, dor<5 / ire<2 management filter, q_std>0).

Pools (each with a size-matched random control drawn from v3b, own fixed seed):
  S0_global_all                  the full v3b pool (reference; no control)
  R_melt / R_snow / R_rain       donors of that observed Parde regime [9]  (thresholds unchanged)
  S1_snowfrac                    snw_pc_syr >= p10 of prediction segments [15]
  S2_climate_envelope            tmp/pre/ari inside the p2-p98 box of prediction segments [15]
  S3_basin_size                  area inside p2-p98 of prediction-segment upstream area [15]
  S4_kmeans_k{K}                 donors in clusters that contain targets/segments, for each K [16]
  S5_euclidean_topN              union of the 300 nearest donors per target, standardised statics [16]
  S6_mahalanobis_topN            same, Mahalanobis (Ledoit-Wolf covariance) [16]
  Z_headwater / Z_mid / Z_mainstem   topology-anchored size tiers [18]
  D_camels_us                    CAMELS-US donors only (new)
  D_no_grdc                      v3b minus GRDC (new)
NOT built: S9 oracle (not deployable), C_k cluster experts, sub-regime pools.

Targets for S4/S5/S6 = today's evaluation gauges (v4 'evaluated', managed removed); selection
uses static attributes only (honest-PUB). Scaler is fit on the v3b donors.

Writes data/basin_lists/donor_strategies_v4/{name}.txt and {name}_val.txt (pool ∩ v3b val),
configs/donor_v4/strat_manifest.txt (for gen_strat_configs.py), data/qc/donor_v4_summary.csv,
data/qc/donor_v4_jaccard.csv and a README.md with every knob value and count.

Run as a job (reads ~9k attribute rows + the cached Parde table; no time series unless the
cache misses donors):  python src/make_donor_pools_v4.py [--dry-run]
"""
import argparse, hashlib, sys
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd

GROUP = Path('/uufs/chpc.utah.edu/common/home/johnsonrc-group2')
REPO = GROUP / 'Meyer' / 'ak_lstm'
UNIFIED = GROUP / 'CARAVAN' / 'caravan_unified'
TS_ROOT, ATTR_ROOT = UNIFIED / 'timeseries' / 'csv', UNIFIED / 'attributes'
QC = REPO / 'data' / 'qc'
LISTS = REPO / 'data' / 'basin_lists'
OUT = LISTS / 'donor_strategies_v4'
MANIFEST = REPO / 'configs' / 'donor_v4' / 'strat_manifest.txt'

TRAIN_START, TRAIN_END = '1981-10-01', '2010-09-30'
SEED = 42
STATICS = ['ele_mt_sav', 'slp_dg_sav', 'cly_pc_sav', 'snd_pc_sav', 'slt_pc_sav', 'soc_th_sav',
           'kar_pc_sse', 'for_pc_sse', 'crp_pc_sse', 'urb_pc_sse', 'lka_pc_sse', 'inu_pc_slt',
           'gla_pc_sse', 'prm_pc_sse', 'snw_pc_syr', 'gwt_cm_sav', 'pre_mm_syr', 'pet_mm_syr',
           'ari_ix_sav', 'cmi_ix_syr', 'tmp_dc_syr', 'run_mm_syr', 'swc_pc_syr']
# nb09 knobs, unchanged
TOPN_PER_TARGET = 300
ENVELOPE_VARS = ['tmp_dc_syr', 'pre_mm_syr', 'ari_ix_sav']
ENVELOPE_PCT = (2, 98)
KMEANS_K_RANGE = range(5, 16)


def read_list(p):
    return [x for x in Path(p).read_text().split() if x]


def load_attr(subset, kind='hydroatlas'):
    frames = []
    for f in (ATTR_ROOT / subset).glob(f'attributes_{kind}_*.csv'):
        t = pd.read_csv(f)
        idc = next(c for c in t.columns if 'gauge_id' in c.lower())
        frames.append(t.set_index(idc))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames)
    return df[~df.index.duplicated(keep='first')]


def ctrl_seed(name):
    return int(hashlib.md5(name.encode()).hexdigest()[:8], 16)


def parde_one(basin):
    sub = basin.split('_')[0]
    try:
        df = pd.read_csv(TS_ROOT / sub / f'{basin}.csv', usecols=['date', 'streamflow'],
                         parse_dates=['date']).set_index('date')
        q = df['streamflow'].loc[TRAIN_START:TRAIN_END].dropna()
        if len(q) < 2 * 365 or q.mean() <= 0:
            return None
        pc = (q.groupby(q.index.month).mean() / q.mean()).reindex(range(1, 13))
        rec = {'basin': basin, **{f'parde_{m:02d}': pc[m] for m in range(1, 13)}}
        rec.update({'parde_range': float(pc.max() - pc.min()), 'parde_feb': float(pc[2]),
                    'parde_jul': float(pc[7]), 'peak_month': int(pc.idxmax())})
        return rec
    except Exception:
        return None


def classify(df):  # nb09 cell 9, MELT_REQUIRES_GLACIER = False
    melt = (df['parde_jul'] >= 1.8) & df['peak_month'].between(6, 8)
    rain = (~melt) & (df['parde_range'] <= 2.4) & (df['parde_feb'] >= 0.5)
    snow = ~(melt | rain)
    return pd.Series(np.select([melt, rain, snow], ['melt', 'rain', 'snow'], default='snow'), index=df.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kmeans-k', default='best,5,10',
                    help="comma list of k for S4; 'best' = silhouette-best in 5..15 (nb09 rule)")
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.covariance import LedoitWolf
    from scipy.spatial.distance import cdist

    donors = read_list(LISTS / 'v3b' / 'donors_train_v3b.txt')
    val_eligible = set(read_list(LISTS / 'v3b' / 'donors_val_v3b.txt'))
    leaked = set(read_list(LISTS / 'leakage_excluded.txt'))
    assert not (set(donors) & leaked), 'v3b pool contains leaked donors'
    asg = pd.read_csv(REPO / 'data/protocol/basin_assignments_v4.csv', dtype=str)
    man = pd.read_csv(REPO / 'data/protocol/managed_flags_v4.csv', dtype={'gauge_id': str})
    excl = set('akmaritime_' + man[man.action == 'exclude'].gauge_id)
    targets = [b for b in asg[asg.eval_status == 'evaluated'].basin_id if b not in excl]
    print(f'v3b donors {len(donors)} | val-eligible {len(val_eligible)} | targets {len(targets)} (managed removed)')

    # ---- feature space [3-4]
    subsets = sorted({b.split('_')[0] for b in donors})
    A_don = pd.concat([load_attr(s) for s in subsets])
    A_don = A_don[~A_don.index.duplicated(keep='first')].reindex(donors)[STATICS].astype(float)
    A_tar = load_attr('akmaritime').reindex(targets)[STATICS].astype(float)
    A_pred = load_attr('akprediction')[STATICS].astype(float)
    for n, A in (('donors', A_don), ('targets', A_tar), ('prediction', A_pred)):
        print(f'  {n:10s} {A.shape}  rows with missing statics: {int(A.isna().any(axis=1).sum())}')
    frac_miss = A_don.isna().any(axis=1).mean()
    if frac_miss > 0.01:
        bad = pd.Series([b.split('_')[0] for b in A_don.index[A_don.isna().any(axis=1)]]).value_counts()
        sys.exit(f'{frac_miss:.1%} of donors have missing statics -- attribute files not readable for: '
                 f'{bad.to_dict()}  (check {ATTR_ROOT}/<subset> links)')
    if A_tar.isna().all(axis=1).any():
        sys.exit(f'targets without attributes: {list(A_tar.index[A_tar.isna().all(axis=1)])}')
    med = A_don.median()
    scaler = StandardScaler().fit(A_don.fillna(med))
    Zd, Zt, Zp = (scaler.transform(X.fillna(med)) for X in (A_don, A_tar, A_pred))

    pools, notes = {}, {}

    def register(name, basins, note=''):
        b = sorted(set(basins))
        if not b:
            sys.exit(f'{name}: empty pool -- refusing to continue ({note})')
        stray = set(b) - set(donors)
        assert not stray, f'{name}: {len(stray)} basins outside v3b'
        pools[name] = b
        notes[name] = note
        print(f'  {name:26s} {len(b):6d}  {note}')

    print('\nPools')
    register('S0_global_all', donors, 'full v3b pool')

    # ---- regimes [6,7,9]: cached Parde table (old pool is a superset), compute any misses
    cache = pd.read_parquet(QC / 'donor_parde.parquet')
    miss = [b for b in donors if b not in cache.index]
    if miss:
        print(f'  Parde cache misses {len(miss)} donors -> computing')
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=8) as ex:
            recs = [r for r in ex.map(parde_one, miss) if r]
        if recs:
            cache = pd.concat([cache, pd.DataFrame(recs).set_index('basin')])
    parde = cache.reindex([b for b in donors if b in cache.index]).copy()
    lat = {}
    for s in subsets:
        o = load_attr(s, 'other')
        latc = next((c for c in o.columns if c.lower() in ('gauge_lat', 'lat')), None)
        if latc is not None:
            lat.update(pd.to_numeric(o[latc], errors='coerce').to_dict())
    lat_s = pd.Series(lat).reindex(parde.index)
    if lat_s.notna().mean() < 0.9:
        sys.exit(f'latitude coverage {lat_s.notna().mean():.1%} -- attributes_other not readable; SH alignment would be wrong')
    south = (lat_s < 0).fillna(False).to_numpy()
    P = parde[[f'parde_{m:02d}' for m in range(1, 13)]].to_numpy()
    P[south] = np.roll(P[south], 6, axis=1)
    parde['parde_feb'], parde['parde_jul'] = P[:, 1], P[:, 6]
    parde['peak_month'] = np.argmax(P, axis=1) + 1
    parde['regime'] = classify(parde)
    print(f'  Parde signatures: {len(parde)} of {len(donors)} donors; {int(south.sum())} SH aligned')
    for reg in ('melt', 'snow', 'rain'):
        register(f'R_{reg}', parde.index[parde.regime == reg], 'observed Parde regime (nb09 thresholds)')

    # ---- S1-S3 [15]
    snow_min = float(np.nanpercentile(A_pred['snw_pc_syr'], 10))
    register('S1_snowfrac', A_don.index[A_don['snw_pc_syr'] >= snow_min], f'snw_pc_syr >= {snow_min:.1f}')
    lo = A_pred[ENVELOPE_VARS].quantile(ENVELOPE_PCT[0] / 100)
    hi = A_pred[ENVELOPE_VARS].quantile(ENVELOPE_PCT[1] / 100)
    box = ((A_don[ENVELOPE_VARS] >= lo) & (A_don[ENVELOPE_VARS] <= hi)).all(axis=1)
    register('S2_climate_envelope', A_don.index[box], f'{ENVELOPE_VARS} in p{ENVELOPE_PCT[0]}-p{ENVELOPE_PCT[1]} of segments')
    area = {}
    for s in subsets:
        o = load_attr(s, 'other')
        ac = next((c for c in o.columns if c.lower() in ('area', 'area_km2', 'area_calc')), None)
        if ac is not None:
            area.update(pd.to_numeric(o[ac], errors='coerce').to_dict())
    area_s = pd.Series(area).reindex(donors)
    acc = pd.read_parquet(REPO / 'data/spatial/nhm_upstream_accumulation.parquet')
    a_lo, a_hi = np.nanpercentile(acc['upstream_area_km2'], [2, 98])
    print(f'  donor area coverage {area_s.notna().mean():.1%}')
    if area_s.notna().mean() < 0.9:
        sys.exit('donor area coverage < 90% -- attributes_other files not readable; S3/Z would be wrong')
    register('S3_basin_size', area_s.index[area_s.between(a_lo, a_hi)], f'area {a_lo:.0f}-{a_hi:.0f} km2')

    # ---- S4 k-means at several k, S5, S6 [16]
    want = [x.strip() for x in a.kmeans_k.split(',') if x.strip()]
    ks = set()
    if 'best' in want:
        sil = {}
        for k in KMEANS_K_RANGE:
            km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Zd)
            sil[k] = silhouette_score(Zd, km.labels_, sample_size=4000, random_state=SEED)
        k_best = max(sil, key=sil.get)
        print('  silhouette by k: ' + ', '.join(f'{k}:{v:.3f}' for k, v in sil.items()) + f'  -> best k={k_best}')
        ks.add(k_best)
    ks |= {int(x) for x in want if x != 'best'}
    for k in sorted(ks):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Zd)
        tc = set(km.predict(Zp)) | set(km.predict(Zt))
        register(f'S4_kmeans_k{k}', A_don.index[np.isin(km.labels_, list(tc))],
                 f'{len(tc)} of {k} clusters contain targets/segments')
    D = cdist(Zt, Zd)
    register('S5_euclidean_topN', {A_don.index[j] for i in range(len(Zt)) for j in np.argsort(D[i])[:TOPN_PER_TARGET]},
             f'union of top {TOPN_PER_TARGET} per target')
    VI = np.linalg.inv(LedoitWolf().fit(Zd).covariance_)
    D = cdist(Zt, Zd, metric='mahalanobis', VI=VI)
    register('S6_mahalanobis_topN', {A_don.index[j] for i in range(len(Zt)) for j in np.argsort(D[i])[:TOPN_PER_TARGET]},
             f'union of top {TOPN_PER_TARGET} per target, Ledoit-Wolf')

    # ---- Z topological size tiers [18]
    head = acc['n_upstream'] <= 1
    HEAD_MAX = float(np.nanpercentile(acc.loc[head, 'upstream_area_km2'], 95))
    MAIN_MIN = float(np.nanpercentile(acc['upstream_area_km2'], 90))
    tier = pd.Series(np.select([area_s <= HEAD_MAX, area_s >= MAIN_MIN], ['headwater', 'mainstem'], 'mid'),
                     index=area_s.index)
    tier[area_s.isna()] = np.nan
    for t in ('headwater', 'mid', 'mainstem'):
        register(f'Z_{t}', tier.index[tier == t], f'HEAD_MAX {HEAD_MAX:.0f}, MAIN_MIN {MAIN_MIN:.0f} km2')

    # ---- dataset pools (new)
    register('D_camels_us', [b for b in donors if b.split('_')[0] == 'camels'], 'CAMELS-US only')
    register('D_no_grdc', [b for b in donors if b.split('_')[0] != 'GRDC'], 'v3b minus GRDC')

    # ---- size-matched controls for every pool except S0
    print('\nSize-matched controls (uniform draw from v3b, fixed per-name seed)')
    for name in [n for n in list(pools) if n != 'S0_global_all']:
        n = len(pools[name])
        cname = f'X_rand_n{n}_for_{name}'
        r = np.random.default_rng(ctrl_seed(cname))
        register(cname, r.choice(donors, size=n, replace=False), f'control for {name}')

    # ---- triage: Jaccard + composition [21]
    names = list(pools)
    J = pd.DataFrame(index=names, columns=names, dtype=float)
    for x in names:
        for y in names:
            sx, sy = set(pools[x]), set(pools[y])
            J.loc[x, y] = len(sx & sy) / len(sx | sy) if (sx | sy) else np.nan
    reg = parde['regime']
    rows = []
    for name, b in pools.items():
        comp = reg.reindex(b).value_counts(normalize=True)
        ds = pd.Series([x.split('_')[0] for x in b]).value_counts(normalize=True)
        near = [o for o in names if o != name and J.loc[name, o] >= 0.8 and not o.startswith('X_rand')
                and not name.startswith('X_rand')]
        rows.append(dict(pool=name, n_donors=len(b), n_val=len(set(b) & val_eligible),
                         frac_rain=round(comp.get('rain', 0), 3), frac_snow=round(comp.get('snow', 0), 3),
                         frac_melt=round(comp.get('melt', 0), 3), frac_grdc=round(ds.get('GRDC', 0), 3),
                         frac_hysets=round(ds.get('hysets', 0), 3), flag='SMALL' if len(b) < 500 else '',
                         near_duplicates=';'.join(near), rule=notes[name]))
    S = pd.DataFrame(rows)
    pd.set_option('display.width', 220)
    print('\n' + S.drop(columns=['rule']).to_string(index=False))

    if a.dry_run:
        print('\n--dry-run: nothing written')
        return
    OUT.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    lines = ['# name  train_list  val_list   (val honoured only with --allow-val-override)']
    for name, b in pools.items():
        (OUT / f'{name}.txt').write_text('\n'.join(b) + '\n')
        (OUT / f'{name}_val.txt').write_text('\n'.join(sorted(set(b) & val_eligible)) + '\n')
        lines.append(f'{name:34s} {OUT / (name + ".txt")} {OUT / (name + "_val.txt")}')
    MANIFEST.write_text('\n'.join(lines) + '\n')
    S.to_csv(QC / 'donor_v4_summary.csv', index=False)
    J.round(3).to_csv(QC / 'donor_v4_jaccard.csv')
    readme = [f'# donor_strategies_v4 — generated {date.today()} by src/make_donor_pools_v4.py', '',
              'Population: data/basin_lists/v3b/donors_train_v3b.txt '
              f'({len(donors)} donors; leakage-filtered, dor<5 & ire<2, q_std>0).',
              f'Targets for S4-S6: {len(targets)} v4 evaluated gauges, managed removed.',
              'Rules and knobs follow notebooks/09_donor_selection_strategies.ipynb; S9 oracle, C_k experts and',
              'sub-regime pools are not built. Controls: X_rand_n<N>_for_<pool>, uniform draw from v3b,',
              'seed = md5(control name).', '', '| pool | n | rule |', '|---|---|---|']
    readme += [f'| {r.pool} | {r.n_donors} | {r.rule} |' for r in S.itertuples()]
    (OUT / 'README.md').write_text('\n'.join(readme) + '\n')
    print(f'\nwrote {len(pools)} pools to {OUT}\nwrote {MANIFEST}\nwrote {QC}/donor_v4_summary.csv, donor_v4_jaccard.csv')


if __name__ == '__main__':
    main()
