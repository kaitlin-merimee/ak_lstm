#!/usr/bin/env python3
import sys, geopandas as gpd, pandas as pd
sys.path.insert(0,'src')
from plot_donor_map import load_caravan_coords, load_basin_list
from pathlib import Path
GROUP = Path('/uufs/chpc.utah.edu/common/home/johnsonrc-group2')
AK = {'alaska','ak_maritime','akmaritime','ak_interior','akinterior',
      'ak_igage','akigage','ak_prediction','akprediction'}

donors = set(open('data/basin_lists/donors_train.txt').read().split()) | \
         set(open('data/basin_lists/donors_val.txt').read().split())
c = load_caravan_coords(GROUP/'CARAVAN/caravan_unified', AK)
c = c[c.gauge_id.isin(donors)]
don = gpd.GeoDataFrame(c, geometry=gpd.points_from_xy(c.lon,c.lat), crs=4326)

dom = gpd.read_file('data/spatial/core_domain_catchments.gpkg')
don = don.to_crs(dom.crs)
don['in_domain'] = don.within(dom.geometry.union_all().buffer(1500).buffer(-1500))

print(don.in_domain.sum(), 'of', len(don), 'donors inside the maritime domain')
print(don[don.in_domain].dataset.value_counts())
don[don.in_domain].drop(columns='geometry').to_csv('data/qc/donors_in_maritime_domain.csv', index=False)