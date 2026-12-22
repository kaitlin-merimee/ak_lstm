"""Collect phase-1 benchmark results into one ranking table.

Scrapes every runs/*/output.log for per-epoch median validation metrics and reports
each run's best epoch. Run anywhere with filesystem access:
    python src/collect_benchmarks.py
"""
import re
from pathlib import Path
import pandas as pd

RUNS = Path('/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm/runs')
PAT = re.compile(r'Epoch (\d+) average validation loss: ([\d.]+) -- Median validation metrics: '
                 r'.*?NSE: ([-\d.]+), MSE: ([-\d.]+), KGE: ([-\d.]+)')

rows = []
for log in sorted(RUNS.glob('*/output.log')):
    run = log.parent.name
    if run.startswith('smoke'):
        continue
    for line in log.read_text(errors='ignore').splitlines():
        m = PAT.search(line)
        if m:
            ep, vloss, nse, mse, kge = m.groups()
            rows.append({'run': run, 'epoch': int(ep), 'val_loss': float(vloss),
                         'NSE': float(nse), 'MSE': float(mse), 'KGE': float(kge)})
df = pd.DataFrame(rows)
if df.empty:
    raise SystemExit('no validation lines found — are runs still in epoch 1?')

best = (df.sort_values('NSE', ascending=False).groupby('run').first()
          .sort_values('NSE', ascending=False))
last = df.sort_values('epoch').groupby('run').last()[['epoch']].rename(columns={'epoch': 'last_epoch'})
out = best.join(last)
print(out.round(4).to_string())
out.to_csv(RUNS / 'benchmark_ranking.csv')
print(f"\nwrote {RUNS / 'benchmark_ranking.csv'}")
print('\nNOTE: this ranks by DONOR-POOL validation NSE (model selection only).')
print('Zero-shot maritime skill comes from the Alaska eval step, not this table.')
