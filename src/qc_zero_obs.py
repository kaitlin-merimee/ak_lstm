import pandas as pd, pathlib
met = pd.read_csv('figures/act1/act1_per_basin_metrics.csv')
piv = met.pivot_table(index='basin', columns='run', values='n_obs')
zero = piv.max(axis=1).fillna(0).eq(0)
ids = sorted(zero[zero].index)
pathlib.Path('data/qc').mkdir(parents=True, exist_ok=True)
with open('data/qc/zero_obs_basins.txt', 'w') as f:
    f.write('\n'.join(ids) + '\n')
print(f'{len(ids)} zero-obs basins of {len(piv)}')
print('scored basins n_obs:'); print(piv[~zero].min(axis=1).describe())
