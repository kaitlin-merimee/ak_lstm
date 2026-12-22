"""Step 2 - APRFC i-gauge table: verified coordinates + linked USGS site + flood categories from the NWS NWPS API,
plus whether each i-gauge is in our Caravan 'akigage' subset (i.e. used for modeling).

    python 02_igauge_table.py                       # i-gauges found in gauge_inventory_combined.gpkg
    python 02_igauge_table.py --lids-csv my.csv     # or supply your own list (column: lid)
    python 02_igauge_table.py --no-nwps             # skip the web pull

Output: OUT/igauges.csv, OUT/igauges.gpkg, OUT/nwps_raw/<LID>.json (raw API responses, for provenance)
"""
import argparse, json, re, time
import numpy as np, pandas as pd
from akh_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--lids-csv"); ap.add_argument("--no-nwps", action="store_true")
ap.add_argument("--node-regex", default="igage|igauge|i-gage|i_gage", help="regex on the inventory node_type column")
args = ap.parse_args()
paths = P()
LID = re.compile(r"^[A-Z]{4}[0-9]$")

# ---------- 1. list of i-gauges ----------
base = None
if args.lids_csv:
    base = pd.read_csv(args.lids_csv); base["lid"] = base[pick(base, ["lid", "nwsli", "id"], "lid")].astype(str).str.upper()
    base["inv_node_type"] = "user_list"
elif paths["inv"]:
    import geopandas as gpd
    inv = gpd.read_file(paths["inv"])
    tcol = pick(inv, ["node_type", "type"], "node_type", required=False)
    sel = inv[inv[tcol].astype(str).str.contains(args.node_regex, case=False, regex=True)].copy() if tcol else inv.copy()
    print(f"[info] inventory node types kept:\n{sel[tcol].value_counts().to_string() if tcol else '(no node_type column)'}")
    best, bf = None, 0
    for c in sel.columns:
        if c == "geometry": continue
        f = sel[c].astype(str).str.strip().str.upper().map(lambda v: bool(LID.match(v))).mean()
        if f > bf: best, bf = c, f
    if best is None or bf < 0.5:
        sys.exit(f"[ERROR] no column in the inventory looks like an NWS LID (best={best}, {bf:.0%}). Use --lids-csv.")
    sel["lid"] = sel[best].astype(str).str.strip().str.upper()
    sel = sel[sel["lid"].map(lambda v: bool(LID.match(v)))]
    sel["inv_lon"] = sel.geometry.to_crs(4326).x; sel["inv_lat"] = sel.geometry.to_crs(4326).y
    sel = sel.rename(columns={tcol: "inv_node_type"}) if tcol else sel
    base = sel.drop(columns="geometry").drop_duplicates("lid")
    print(f"[info] LID column = '{best}'; {len(base)} unique i-gauge LIDs")
else:
    sys.exit("[ERROR] no inventory gpkg found and no --lids-csv given")
base = base.reset_index(drop=True)

# ---------- 2. NWPS (NWS National Water Prediction Service) ----------
def dig(d, path):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d: return np.nan
        d = d[k]
    return d

rawdir = OUT / "nwps_raw"; rawdir.mkdir(exist_ok=True)
FIELDS = {"nwps_name": "name", "nwps_lat": "latitude", "nwps_lon": "longitude", "nwps_usgs_id": "usgsId", "nwps_reach_id": "reachId",
          "nwps_state": "state.abbreviation", "nwps_county": "county", "nwps_rfc": "rfc.abbreviation", "nwps_wfo": "wfo.abbreviation",
          "nwps_timezone": "timeZone", "nwps_pedts_observed": "pedts.observed", "nwps_pedts_forecast": "pedts.forecast",
          "stage_units": "flood.stageUnits", "flow_units": "flood.flowUnits",
          **{f"{c}_stage": f"flood.categories.{c}.stage" for c in ("action", "minor", "moderate", "major")},
          **{f"{c}_flow": f"flood.categories.{c}.flow" for c in ("action", "minor", "moderate", "major")}}
if not args.no_nwps:
    import requests
    rows, nfail = [], 0
    for lid in base["lid"]:
        rec = {"lid": lid}
        try:
            r = requests.get(f"https://api.water.noaa.gov/nwps/v1/gauges/{lid}", timeout=30, headers={"Accept": "application/json"})
            r.raise_for_status(); j = r.json()
            (rawdir / f"{lid}.json").write_text(json.dumps(j, indent=1))
            rec.update({k: dig(j, v) for k, v in FIELDS.items()}); rec["nwps_ok"] = True
        except Exception as e:
            nfail += 1; rec["nwps_ok"] = False; print(f"[warn] NWPS failed for {lid}: {e.__class__.__name__}")
        rows.append(rec); time.sleep(0.25)
    base = base.merge(pd.DataFrame(rows), on="lid", how="left")
    print(f"[ok] NWPS: {len(base) - nfail}/{len(base)} LIDs returned")
    base["is_forecast_point"] = base["nwps_pedts_forecast"].notna() & (base["nwps_pedts_forecast"].astype(str).str.len() > 0)
    base["linked_usgs_site"] = base["nwps_usgs_id"].map(norm_site)
for c in ("nwps_lat", "nwps_lon"):
    if c in base: base[c] = pd.to_numeric(base[c], errors="coerce")
base["lat"] = base["nwps_lat"] if "nwps_lat" in base else np.nan
base["lon"] = base["nwps_lon"] if "nwps_lon" in base else np.nan
if "inv_lat" in base:
    base["lat"] = base["lat"].fillna(base["inv_lat"]); base["lon"] = base["lon"].fillna(base["inv_lon"])
    base["coord_offset_km_inventory_vs_nwps"] = np.hypot((base["inv_lat"] - base["nwps_lat"]) * 111.0,
        (base["inv_lon"] - base["nwps_lon"]) * 111.0 * np.cos(np.radians(base["lat"]))) if "nwps_lat" in base else np.nan
base["coord_source"] = np.where(base.get("nwps_lat", pd.Series(np.nan, index=base.index)).notna(), "NWPS API", "inventory gpkg")

# ---------- 3. modeling membership ----------
files = find_caravan_attr_files("hydroatlas")
ak = set()
if "akigage" in files:
    g = pd.read_csv(files["akigage"])
    ak = set(g[pick(g, ["gauge_id"], "gauge_id")].astype(str).str.split("_", n=1).str[-1].str.upper())
base["in_caravan_akigage"] = base["lid"].isin(ak)
if "linked_usgs_site" in base and (OUT / "usgs_gauges.csv").exists():
    u = pd.read_csv(OUT / "usgs_gauges.csv", dtype={"site_no": str})
    m = u.set_index("site_no")["model_role"]
    base["linked_usgs_model_role"] = base["linked_usgs_site"].map(m)
    if "finetune_role" in u: base["linked_usgs_finetune_role"] = base["linked_usgs_site"].map(u.set_index("site_no")["finetune_role"])
print(f"[info] in Caravan akigage subset: {int(base['in_caravan_akigage'].sum())}/{len(base)}")

front = ["lid", "nwps_name", "in_caravan_akigage", "is_forecast_point", "lat", "lon", "coord_source", "linked_usgs_site",
         "linked_usgs_model_role", "linked_usgs_finetune_role"]
base = base[[c for c in front if c in base.columns] + [c for c in base.columns if c not in front]]
base.to_csv(OUT / "igauges.csv", index=False)
import geopandas as gpd
G = base.dropna(subset=["lat", "lon"])
gpd.GeoDataFrame(G, geometry=gpd.points_from_xy(G["lon"], G["lat"]), crs="EPSG:4326").to_file(OUT / "igauges.gpkg", layer="igauges", driver="GPKG")
print(f"[done] {len(base)} i-gauges -> {OUT/'igauges.csv'}")
