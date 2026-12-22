import pandas as pd
met = pd.read_csv('figures/act1/act1_per_basin_metrics.csv')
print(met.groupby('run').n_obs.agg(['min','median','max','count']).sort_values('max'))
print()
bad = met.run.str.contains('pln90|pln365|pln30')
piv = met[~bad].pivot_table(index='basin', columns='run', values='n_obs')
print(f'pln=1 runs only: {piv.shape[1]} runs, {piv.shape[0]} basins')
print('consistent across runs:', bool(piv.min(axis=1).eq(piv.max(axis=1)).all()))
print('n_obs == 0:', int(piv.max(axis=1).eq(0).sum()))
print(piv.max(axis=1).describe())
try:
    nostd = {l.strip() for l in open('/tmp/nostd.txt') if l.strip()}
    sub = piv.max(axis=1)[piv.index.isin(nostd)]
    print(f'\nof the {len(nostd)} NH-flagged basins, {len(sub)} in table:')
    print(sub.describe())
except FileNotFoundError:
    print('\n/tmp/nostd.txt missing')
