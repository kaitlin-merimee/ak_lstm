#!/usr/bin/env python
"""apply_basin_polygon_rule.py -- basin polygon rule v1 (decided 2026-10-06).

For every evaluation candidate (the evaluated gauges plus the nine
fabric-resolution-limit exclusions):

  1. fabric area within 10% of NWIS area        -> keep the fabric polygon
  2. >10% off and a USGS reference polygon exists
     whose own area is within 10% of NWIS        -> use the USGS polygon
     (several --ref files may be given; the first one holding a gauge wins)
  3. otherwise                                    -> exclude, reason recorded

Forcing and static attributes are derived from the chosen polygon.
Streamflow stays normalized by NWIS area (the Oct 1 correction).

Read-only by default. --write creates two NEW files and refuses to
overwrite either:
  data/protocol/basin_polygon_rule_v1.csv     one row per candidate
  data/spatial/usgs_ref_polygons_v1.gpkg      the swapped-in polygons
                                              (gauge_id = akmaritime_<site>)
Nothing existing is modified.

Run from the repo root:
  python src/apply_basin_polygon_rule.py            # dry run, prints table
  python src/apply_basin_polygon_rule.py --write
"""
import argparse
import re
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

RES_LIMIT = ["15052000", "15055500", "15106920", "15106970", "15216000",
             "15238982", "15261000", "15285000", "15290000"]  # handoff v20 §2.1
EQUAL_AREA = "EPSG:3338"  # Alaska Albers


def site_col(gdf):
    """Find the column holding USGS site numbers (8-15 digits, starting 15)."""
    best, hits = None, 0
    for c in gdf.columns:
        if c == "geometry":
            continue
        v = gdf[c].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        n = v.str.fullmatch(r"15\d{6,13}").sum()
        if n > hits:
            best, hits = c, n
    if best is None or hits < 0.5 * len(gdf):
        sys.exit(f"Could not identify a site-number column; columns: {list(gdf.columns)}")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gauges", default="data/handoff_undergrad/usgs_gauges.csv")
    ap.add_argument("--ref", nargs="+",
                    default=["data/handoff_undergrad/usgs_ref_basins/USGS_AK_GageBasinDA_SFR2020.shp"],
                    help="reference polygon files in priority order")
    ap.add_argument("--tol", type=float, default=0.10)
    ap.add_argument("--out-csv", default="data/protocol/basin_polygon_rule_v1.csv")
    ap.add_argument("--out-gpkg", default="data/spatial/usgs_ref_polygons_v1.gpkg")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    g = pd.read_csv(a.gauges, dtype={"site_no": str})
    g = g.drop(columns=[c for c in ["geometry"] if c in g.columns])
    if g.site_no.duplicated().any():
        sys.exit(f"duplicate site_no in {a.gauges}: {g.site_no[g.site_no.duplicated()].tolist()}")

    # candidates
    is_eval = g.model_role.eq("evaluated")
    is_res = g.site_no.isin(RES_LIMIT)
    bad = g[is_res & is_eval]
    if len(bad):
        sys.exit(f"resolution-limit gauges unexpectedly evaluated: {bad.site_no.tolist()}")
    missing = sorted(set(RES_LIMIT) - set(g.site_no))
    if missing:
        sys.exit(f"resolution-limit gauges missing from {a.gauges}: {missing}")
    c = g[is_eval | is_res].copy()
    c["was"] = c.model_role.where(is_eval[c.index], "excluded_resolution_limit")
    print(f"candidates: {len(c)} ({int(is_eval.sum())} evaluated + {int(is_res.sum())} resolution-limit)")

    for col in ["nhm_area_km2", "nwis_area_km2"]:
        if c[col].isna().any():
            sys.exit(f"missing {col} for {c.loc[c[col].isna(), 'site_no'].tolist()}")
    c["fabric_dev"] = (c.nhm_area_km2 - c.nwis_area_km2).abs() / c.nwis_area_km2

    # reference polygons
    parts = []
    for f in a.ref:
        ri = gpd.read_file(f)
        sc = site_col(ri)
        ri["site_no"] = ri[sc].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        ri = ri[ri.site_no.isin(c.site_no)][["site_no", "geometry"]].to_crs(EQUAL_AREA)
        if ri.site_no.duplicated().any():
            print(f"note: {ri.site_no.duplicated().sum()} duplicate rows dissolved in {Path(f).name}")
            ri = ri.dissolve(by="site_no", as_index=False)
        ri["ref_source"] = Path(f).stem
        new = ri[~ri.site_no.isin([s for p in parts for s in p.site_no])]
        print(f"reference {Path(f).name}: site column '{sc}', {len(ri)} candidates have a polygon, "
              f"{len(new)} not in an earlier file")
        parts.append(new)
    r = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=EQUAL_AREA)
    r["geometry"] = r.geometry.make_valid()
    r["ref_area_km2"] = r.area / 1e6

    c = c.merge(r[["site_no", "ref_area_km2", "ref_source"]], on="site_no", how="left")
    c["ref_dev"] = (c.ref_area_km2 - c.nwis_area_km2).abs() / c.nwis_area_km2

    def decide(x):
        if x.fabric_dev <= a.tol:
            return "fabric", "evaluated", ""
        if pd.isna(x.ref_area_km2):
            return "none", "excluded", f"fabric area {x.fabric_dev:.0%} off NWIS; no USGS reference polygon"
        if x.ref_dev > a.tol:
            return "none", "excluded", (f"fabric area {x.fabric_dev:.0%} off NWIS; USGS reference polygon "
                                        f"also {x.ref_dev:.0%} off (review NWIS area)")
        return "usgs_ref", "evaluated", ""

    c[["polygon_source", "status_v1", "exclusion_reason_v1"]] = c.apply(
        lambda x: pd.Series(decide(x)), axis=1)
    c["inputs_rebuild"] = c.polygon_source.eq("usgs_ref")

    cols = ["site_no", "station_nm", "was", "nhm_area_km2", "nwis_area_km2", "fabric_dev",
            "ref_area_km2", "ref_dev", "ref_source", "polygon_source", "status_v1", "exclusion_reason_v1",
            "inputs_rebuild"]
    cols = [x for x in cols if x in c.columns]
    out = c[cols].sort_values(["polygon_source", "fabric_dev"])

    show = out[out.polygon_source != "fabric"].copy()
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print("\nGauges that change (everything else keeps its fabric polygon):")
        print(show.drop(columns=[x for x in ["station_nm"] if x in show]).round(3).to_string(index=False))

    n_eval = (out.status_v1 == "evaluated").sum()
    print("\nSummary")
    print(f"  keep fabric polygon        : {(out.polygon_source == 'fabric').sum()}")
    print(f"  switch to USGS polygon     : {(out.polygon_source == 'usgs_ref').sum()} "
          f"(of them reinstated: {((out.polygon_source == 'usgs_ref') & (out.was != 'evaluated')).sum()})")
    print(f"  newly excluded (was eval)  : {((out.status_v1 == 'excluded') & (out.was == 'evaluated')).sum()}")
    print(f"  stay excluded (res. limit) : {((out.status_v1 == 'excluded') & (out.was != 'evaluated')).sum()}")
    print(f"  evaluation set             : {int(is_eval.sum())} -> {n_eval}")

    if not a.write:
        print("\nDry run. Re-run with --write to create the two output files.")
        return
    for p in [a.out_csv, a.out_gpkg]:
        if Path(p).exists():
            sys.exit(f"{p} exists; refusing to overwrite. Move it aside first.")
    out.to_csv(a.out_csv, index=False)
    swap = r[r.site_no.isin(out.loc[out.polygon_source == "usgs_ref", "site_no"])].copy()
    swap["gauge_id"] = "akmaritime_" + swap.site_no
    swap["area_km2"] = swap.ref_area_km2
    swap["polygon_source"] = "usgs_ref:" + swap.ref_source
    swap[["gauge_id", "site_no", "area_km2", "polygon_source", "geometry"]].to_file(a.out_gpkg, driver="GPKG")
    print(f"\nwrote {a.out_csv} ({len(out)} rows) and {a.out_gpkg} ({len(swap)} polygons, {EQUAL_AREA})")


if __name__ == "__main__":
    main()
