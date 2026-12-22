"""Step 0 - print the schema of every input file so column names can be confirmed. Safe, read-only.
    python 00_inspect_inputs.py | tee inspect_report.txt
"""
import pandas as pd
from akh_common import *

def show_df(name, df, n=2):
    print(f"\n=== {name}: {len(df)} rows x {df.shape[1]} cols")
    print(", ".join(f"{c}[{str(t)}]" for c, t in df.dtypes.items()))
    with pd.option_context("display.width", 250, "display.max_columns", 60, "display.max_colwidth", 40):
        print(df.head(n).to_string())

p = P()
print("Resolved paths:")
for k, v in p.items():
    print(f"  {k:10s} {v}")
show_df("basin_assignments", read_csv_ids(p["assign"]))
show_df("gauge_area_qc", pd.read_parquet(p["area_qc"]))
show_df("spine", pd.read_parquet(p["spine"]))
if p["interior"]:
    show_df("interior_donor_inventory", pd.read_parquet(p["interior"]))
if p["por_csv"]:
    show_df("usgs_gages_period_of_record.csv", pd.read_csv(p["por_csv"]))
import geopandas as gpd, pyogrio
for k in ("core_cats", "inv", "fabric", "atlas"):
    if not p[k]:
        print(f"\n(skipping {k}: not found)"); continue
    for lyr, geom in pyogrio.list_layers(p[k]):
        g = gpd.read_file(p[k], layer=lyr, rows=3)
        n = pyogrio.read_info(p[k], layer=lyr)["features"]
        print(f"\n=== {k} / layer '{lyr}' ({geom}): {n} features, crs={g.crs}")
        print(", ".join(f"{c}[{t}]" for c, t in g.drop(columns="geometry").dtypes.items()))
        if k == "inv":
            full = gpd.read_file(p[k], layer=lyr)
            for c in full.columns:
                if "type" in c.lower():
                    print(f"value_counts({c}):\n{full[c].value_counts(dropna=False).to_string()}")
for kind in ("hydroatlas",):
    files = find_caravan_attr_files(kind)
    print(f"\nCaravan {kind} attribute files found: {files if files else 'NONE (set AKH_CARAVAN=/path/to/caravan_unified)'}")
    for ds, f in files.items():
        show_df(f"{ds}/{f.name}", pd.read_csv(f, nrows=3))
