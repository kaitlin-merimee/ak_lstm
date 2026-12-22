#!/usr/bin/env python
"""rebuild_hydroatlas_attrs.py -- Caravan-style HydroATLAS attributes for the
evaluated AK maritime gauges (basin polygon rule v1).

Notebook 06 gave each AK basin the values of ONE BasinATLAS level-12 unit (the
one near the gauge whose UP_AREA best matched the fabric area). Caravan, which
every donor comes from, aggregates over the basin polygon instead. This script
does it Caravan's way, on each gauge's chosen polygon:

  * intersect the polygon with BasinATLAS level-12 units (equal-area EPSG:3338)
  * *_smj (class) attributes   -> area-weighted majority (wet_cl_smj: -999 -> 13)
  * pour-point attributes (third token starts with 'p', e.g. dor_pc_pva)
                               -> most downstream unit (largest UP_AREA) with
                                  > 50% of its own area inside the basin
                                  (fallback: unit with the largest overlap)
  * everything else            -> area-weighted mean of values > -999
  * area_fraction_used_for_aggregation = covered area / basin area

Polygons: usgs_ref_polygons_v1.gpkg for the 24 swapped gauges, the fabric
'basins' layer of ak_handoff_package.gpkg for the rest.

Modes:
  compute  -> data/attributes_v4/attributes_hydroatlas_akmaritime_eval_v1.csv
              plus a comparison with the current Caravan file. Read-only.
  apply    -> backs up attributes/akmaritime/attributes_hydroatlas_akmaritime.csv
              (to _backup_polygon_rule_v1/), replaces the rows of the evaluated
              gauges, keeps every other row and the exact column order.
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CU = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN/caravan_unified")
LEV12 = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/alaska_spatial/BasinATLAS_v10_lev12_AK.gpkg")
SUB = "akmaritime"
EQUAL_AREA = "EPSG:3338"
MODEL_ATTRS = ["ele_mt_sav", "slp_dg_sav", "cly_pc_sav", "snd_pc_sav", "slt_pc_sav", "soc_th_sav",
               "kar_pc_sse", "for_pc_sse", "crp_pc_sse", "urb_pc_sse", "lka_pc_sse", "inu_pc_slt",
               "gla_pc_sse", "prm_pc_sse", "snw_pc_syr", "gwt_cm_sav", "pre_mm_syr", "pet_mm_syr",
               "ari_ix_sav", "cmi_ix_syr", "tmp_dc_syr", "run_mm_syr", "swc_pc_syr"]  # c3 configs


def site_of(series):
    return series.astype(str).str.extract(r"(15\d{6,13})", expand=False)


def id_col(gdf):
    best, hits = None, 0
    for c in gdf.columns:
        if c == "geometry":
            continue
        n = site_of(gdf[c]).notna().sum()
        if n > hits:
            best, hits = c, n
    if best is None or hits < 0.5 * len(gdf):
        sys.exit(f"no site-number column found; columns {list(gdf.columns)}")
    return best


def kind(attr):
    if attr.endswith("_smj"):
        return "majority"
    parts = attr.split("_")
    if len(parts) >= 3 and parts[-1].startswith("p"):
        return "pour"
    return "mean"


def aggregate(basins, lev, attrs):
    """basins: GeoDataFrame [site_no, geometry]; lev: level-12 units (both EPSG:3338)."""
    import geopandas as gpd
    lev = lev.copy()
    lev["_unit_area"] = lev.area
    lev["_uid"] = np.arange(len(lev))
    inter = gpd.overlay(basins[["site_no", "geometry"]], lev[["_uid", "geometry"]],
                        how="intersection", keep_geom_type=True)
    inter["w"] = inter.area
    inter = inter.merge(lev.drop(columns="geometry"), on="_uid")
    barea = basins.set_index("site_no").area
    rows = []
    for s, g in inter.groupby("site_no"):
        row = {"site_no": s,
               "area_fraction_used_for_aggregation": float(g.w.sum() / barea[s]),
               "n_units": len(g)}
        frac_in = g.w / g._unit_area
        cand = g[frac_in > 0.5]
        pour = (cand if len(cand) else g.loc[[frac_in.idxmax()]]).sort_values("UP_AREA").iloc[-1]
        for a in attrs:
            if a not in g.columns:
                row[a] = np.nan
                continue
            v = pd.to_numeric(g[a], errors="coerce").to_numpy(dtype=float)
            w = g.w.to_numpy()
            k = kind(a)
            if k == "pour":
                row[a] = pour[a]
                continue
            if a == "wet_cl_smj":
                v = np.where(v == -999, 13, v)
            ok = np.isfinite(v) & (v > -999)
            if not ok.any():
                row[a] = np.nan
            elif k == "majority":
                row[a] = int(np.bincount(v[ok].astype(int), weights=w[ok]).argmax())
            else:
                row[a] = float(np.average(v[ok], weights=w[ok]))
        rows.append(row)
    out = pd.DataFrame(rows)
    missing = sorted(set(basins.site_no) - set(out.site_no))
    if missing:
        sys.exit(f"basins with no level-12 overlap: {missing}")
    return out


def current_file():
    return CU / "attributes" / SUB / f"attributes_hydroatlas_{SUB}.csv"


def do_compute(a):
    import geopandas as gpd
    rule = pd.read_csv(a.rule, dtype={"site_no": str})
    ev = rule[rule.status_v1 == "evaluated"]
    ref = gpd.read_file(a.ref_polygons).to_crs(EQUAL_AREA)
    ref["site_no"] = site_of(ref[id_col(ref)])
    fab = gpd.read_file(a.fabric, layer=a.fabric_layer).to_crs(EQUAL_AREA)
    fc = id_col(fab)
    fab["site_no"] = site_of(fab[fc])
    print(f"fabric layer '{a.fabric_layer}': id column '{fc}', {fab.site_no.notna().sum()} polygons")

    use_ref = set(ev.loc[ev.polygon_source == "usgs_ref", "site_no"])
    use_fab = set(ev.loc[ev.polygon_source == "fabric", "site_no"])
    miss = sorted((use_ref - set(ref.site_no)) | (use_fab - set(fab.site_no)))
    if miss:
        sys.exit(f"no polygon for evaluated gauges: {miss}")
    if fab[fab.site_no.isin(use_fab)].site_no.duplicated().any():
        sys.exit("duplicate fabric polygons for one gauge")
    basins = pd.concat([ref[ref.site_no.isin(use_ref)][["site_no", "geometry"]].assign(src="usgs_ref"),
                        fab[fab.site_no.isin(use_fab)][["site_no", "geometry"]].assign(src="fabric")],
                       ignore_index=True)
    basins = gpd.GeoDataFrame(basins, crs=EQUAL_AREA)
    basins["geometry"] = basins.geometry.make_valid()

    # area sanity: the polygon used must agree with the rule table
    chk = basins.assign(poly_km2=basins.area / 1e6).merge(ev[["site_no", "nwis_area_km2", "nhm_area_km2"]], on="site_no")
    chk["dev_nwis"] = (chk.poly_km2 / chk.nwis_area_km2 - 1).abs()
    bad = chk[chk.dev_nwis > 0.10 + 1e-6]
    if len(bad):
        print(bad[["site_no", "src", "poly_km2", "nwis_area_km2", "nhm_area_km2"]].round(2).to_string(index=False))
        sys.exit("polygons above are >10% off NWIS area -- the fabric 'basins' layer is not the polygon "
                 "the rule assumed. Stop and check.")
    print(f"{len(basins)} basin polygons (ref {len(use_ref)}, fabric {len(use_fab)}), all within 10% of NWIS")

    cam = pd.read_csv(CU / "attributes/camels/attributes_hydroatlas_camels.csv", nrows=0).columns.tolist()
    attrs = [c for c in cam if c not in ("gauge_id", "area_fraction_used_for_aggregation")]
    lev = gpd.read_file(LEV12, bbox=tuple(basins.to_crs(4326).total_bounds)).to_crs(EQUAL_AREA)
    print(f"level-12 units in bbox: {len(lev)}; attributes: {len(attrs)} "
          f"(mean {sum(kind(x) == 'mean' for x in attrs)}, majority {sum(kind(x) == 'majority' for x in attrs)}, "
          f"pour point {sum(kind(x) == 'pour' for x in attrs)})")
    absent = [x for x in attrs if x not in lev.columns]
    if absent:
        print(f"note: not in BasinATLAS, left NaN as in nb06: {absent}")
    new = aggregate(basins, lev, attrs).merge(basins[["site_no", "src"]], on="site_no")
    print("units per basin:", new.n_units.describe()[["min", "50%", "max"]].to_dict(),
          "| coverage fraction min:", round(new.area_fraction_used_for_aggregation.min(), 3))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(a.out, index=False)
    print(f"wrote {a.out} ({len(new)} gauges)")

    old = pd.read_csv(current_file())
    old["site_no"] = site_of(old.gauge_id)
    m = new.merge(old, on="site_no", suffixes=("", "_old"), how="left")
    if m["gauge_id"].isna().any():
        print(f"note: {m.gauge_id.isna().sum()} evaluated gauges have no row in the current file "
              f"({sorted(m.loc[m.gauge_id.isna(), 'site_no'])}) -- apply will add them")
    print("\nModel attributes, current (one outlet unit) vs new (whole basin):")
    rows = []
    for x in MODEL_ATTRS:
        m[x] = pd.to_numeric(m[x], errors="coerce").astype(float)
        m[f"{x}_old"] = pd.to_numeric(m[f"{x}_old"], errors="coerce").astype(float)
        d = (m[x] - m[f"{x}_old"]).abs()
        rows.append({"attr": x, "median_abs_change": d.median(), "p90_abs_change": d.quantile(0.9),
                     "n_changed_>5pct": int(((m[x] - m[f"{x}_old"]).abs() >
                                            0.05 * m[f"{x}_old"].abs().clip(lower=1e-9)).sum())})
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def do_apply(a):
    new = pd.read_csv(a.out, dtype={"site_no": str})
    f = current_file()
    b = f.parent / "_backup_polygon_rule_v1" / f.name
    if b.exists():
        sys.exit(f"{b} exists -- already applied. Restore it first to re-apply.")
    old = pd.read_csv(f)
    cols = old.columns.tolist()
    old["site_no"] = site_of(old.gauge_id)
    prefix = old.gauge_id.dropna().iloc[0].rsplit("_", 1)[0]
    keep = old[~old.site_no.isin(new.site_no)]
    add = new.assign(gauge_id=prefix + "_" + new.site_no)
    for c in cols:
        if c not in add.columns:
            add[c] = np.nan
    out = pd.concat([keep[cols], add[cols]], ignore_index=True)
    b.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(f, b)
    tmp = f.with_suffix(".csv.tmp")
    out.to_csv(tmp, index=False)
    tmp.replace(f)
    print(f"replaced {old.site_no.isin(new.site_no).sum()} rows, added "
          f"{(~new.site_no.isin(old.site_no)).sum()}, kept {len(keep)}; backup {b}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["compute", "apply"])
    ap.add_argument("--rule", default="data/protocol/basin_polygon_rule_v1.csv")
    ap.add_argument("--ref-polygons", default="data/spatial/usgs_ref_polygons_v1.gpkg")
    ap.add_argument("--fabric", default="data/handoff_undergrad/ak_handoff_package.gpkg")
    ap.add_argument("--fabric-layer", default="basins")
    ap.add_argument("--out", default="data/attributes_v4/attributes_hydroatlas_akmaritime_eval_v1.csv")
    a = ap.parse_args()
    {"compute": do_compute, "apply": do_apply}[a.mode](a)


if __name__ == "__main__":
    main()
