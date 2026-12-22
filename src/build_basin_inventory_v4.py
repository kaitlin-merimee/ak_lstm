#!/usr/bin/env python
"""Build one basin inventory table (v4) for collaborators and the CHPS crosswalk.

Combines the v4 evaluation set (assignments, flags, folds, regimes) with the
donor pools used to train the c3 backbones, and writes:

  data/protocol/basin_inventory_v4.csv   one row per basin
  data/protocol/basin_inventory_v4_summary.txt

Run from the repo root on CHPC (login node is fine; no GPU, no NH):

  python src/build_basin_inventory_v4.py \
      --donor-lists data/basin_lists/v3b/donors_train_v3b.txt data/basin_lists/v3b/donors_val_v3b.txt

Columns that can't be found are left blank and reported; the script never guesses
silently. The chps_forecast_point column is blank until APRFC sends its list.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path.cwd()

# Rough boxes for flagging only (outlet lat/lon). Not used for any modelling decision.
YUKON_BOX = dict(lat=(60.0, 69.7), lon=(-141.0, -123.8))
AK_LON_MAX = -141.0  # west of the AK–YT border


def pick(df, candidates, label, required=False):
    """Return the first column in df matching a candidate name (case-insensitive)."""
    low = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in low:
            return low[c.lower()]
    msg = f"[{label}] none of {candidates} in columns: {list(df.columns)}"
    if required:
        sys.exit("ERROR " + msg)
    print("  note: " + msg)
    return None


def site_no(x):
    """USGS site number from 'akmaritime_15011880', '15011880', 15011880 → '15011880'."""
    m = re.search(r"(\d{8,15})$", str(x).strip())
    return m.group(1) if m else str(x).strip()


def read_any(path):
    path = Path(path)
    if not path.exists():
        print(f"  missing: {path}")
        return None
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, dtype=str)


def region_of(lat, lon):
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError):
        return ""
    if lon <= AK_LON_MAX and lat >= 51:
        return "AK"
    if YUKON_BOX["lat"][0] <= lat <= YUKON_BOX["lat"][1] and YUKON_BOX["lon"][0] <= lon <= YUKON_BOX["lon"][1]:
        return "YT"
    if 48.3 <= lat < 60 and -139.1 <= lon <= -114:
        return "BC/AB"
    return "other"


def eval_table(a):
    print("Evaluation set")
    asg = read_any(a.assignments)
    if asg is None:
        sys.exit("ERROR: assignments file is required")
    idc = pick(asg, ["usgs_site_no", "site_no", "gauge_id", "basin_id", "basin"], "assignments id", required=True)
    out = pd.DataFrame({"site_no": asg[idc].map(site_no)})
    out["basin_id"] = "akmaritime_" + out["site_no"]
    out["source"] = "USGS"
    for name, cands in {
        "gauge_name": ["station_nm", "gauge_name", "name", "site_name"],
        "status_v4": ["status", "evaluated", "eval_status", "role"],
        "exclusion_reason": ["exclude_reason", "exclusion_reason", "reason"],
        "polygon_source": ["polygon_source"],
        "nwis_area_km2": ["nwis_area_km2", "drain_area_km2"],
        "fabric_area_km2": ["nhm_area_km2"],
        "pct_diff": ["pct_diff"],
    }.items():
        c = pick(asg, cands, f"assignments {name}")
        out[name] = asg[c].values if c else ""

    flags = read_any(a.flags)
    if flags is not None:
        fid = pick(flags, ["usgs_site_no", "site_no", "gauge_id", "basin_id", "basin"], "flags id", required=True)
        flags = flags.assign(site_no=flags[fid].map(site_no)).drop(columns=[fid])
        keep = [c for c in flags.columns if c != "site_no"]
        out = out.merge(flags[["site_no"] + keep].add_prefix("flag_").rename(columns={"flag_site_no": "site_no"}),
                        on="site_no", how="left")

    folds = read_any(a.folds)
    if folds is not None:
        fid = pick(folds, ["usgs_site_no", "site_no", "gauge_id", "basin_id", "basin"], "folds id", required=True)
        fc = pick(folds, ["fold", "spatial_fold", "fold_id", "Kfold_group"], "folds fold")
        if fc:
            out = out.merge(pd.DataFrame({"site_no": folds[fid].map(site_no), "spatial_fold": folds[fc]}),
                            on="site_no", how="left")

    reg = read_any(a.regimes)
    if reg is not None:
        rid = pick(reg, ["basin_id", "usgs_site_no", "site_no", "basin"], "regimes id", required=True)
        rc = pick(reg, ["regime", "regime_label", "label"], "regimes regime")
        if rc:
            out = out.merge(pd.DataFrame({"site_no": reg[rid].map(site_no), "regime": reg[rc]}),
                            on="site_no", how="left")

    inv = read_any(a.gauge_coords)
    if inv is not None:
        iid = pick(inv, ["usgs_site_no", "site_no", "gauge_id", "basin_id", "basin"], "coords id")
        la = pick(inv, ["dec_lat_va", "lat", "latitude", "gauge_lat"], "coords lat")
        lo = pick(inv, ["dec_long_va", "lon", "longitude", "gauge_lon"], "coords lon")
        if iid and la and lo:
            out = out.merge(pd.DataFrame({"site_no": inv[iid].map(site_no), "lat": inv[la], "lon": inv[lo]})
                            .drop_duplicates("site_no"), on="site_no", how="left")
    for c in ("lat", "lon"):
        if c not in out:
            out[c] = ""

    out["role"] = "evaluation"
    out["boundary"] = out["polygon_source"].map(
        {"fabric": "NHM geospatial fabric, AK (Bock et al. 2024)", "usgs_ref": "USGS reference polygon"}).fillna("")
    out["region"] = "AK"
    print(f"  {len(out)} rows")
    return out


def donor_table(a):
    print("Donor pools")
    ids = {}
    for p in a.donor_lists:
        p = Path(p)
        if not p.exists():
            print(f"  missing: {p}")
            continue
        for line in p.read_text().split():
            ids.setdefault(line.strip(), []).append(p.stem)
    if not ids:
        print("  no donor lists read; skipping donors")
        return pd.DataFrame()
    d = pd.DataFrame({"basin_id": list(ids), "donor_lists": [";".join(v) for v in ids.values()]})
    d["source"] = d["basin_id"].str.split("_").str[0]

    # Caravan attributes_other_<subdataset>.csv: gauge_lat, gauge_lon, area, country, gauge_name
    rows = []
    # Find every Caravan attributes_other_*.csv (these carry gauge_lat/gauge_lon) under the
    # given roots, skipping timeseries/shapefile folders so the walk stays fast.
    import os
    files = []
    for root in a.caravan_attrs:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d.lower() not in ("timeseries", "shapefiles", "netcdf", "csv")
                           and not d.startswith(".")]
            files += [Path(dirpath) / f for f in filenames
                      if f.startswith("attributes_other_") and f.endswith(".csv")]
    files = sorted(set(files))
    print(f"  attributes_other files found: {len(files)}")
    for f in files:
        print(f"    {f}")
    for f in files:
        t = pd.read_csv(f, dtype=str)
        gid = pick(t, ["gauge_id"], f.name)
        if gid:
            rows.append(t.rename(columns={gid: "basin_id"}))
    if rows:
        other = pd.concat(rows, ignore_index=True).drop_duplicates("basin_id")
        keep = [c for c in ["basin_id", "gauge_name", "gauge_lat", "gauge_lon", "area", "country"] if c in other]
        d = d.merge(other[keep], on="basin_id", how="left")
        d = d.rename(columns={"gauge_lat": "lat", "gauge_lon": "lon", "area": "area_km2"})
    else:
        print(f"  no attributes_other_*.csv under {a.caravan_attrs}; donor coordinates left blank")
    for c in ("lat", "lon", "area_km2", "gauge_name", "country"):
        if c not in d:
            d[c] = ""

    d["role"] = "donor"
    d["boundary"] = d["source"].str.lower().map({
        "hysets": "HYSETS watershed polygon",
        "grdc": "GRDC (Caravan extension) polygon",
        "camels": "CAMELS-US polygon",
    }).fillna("source dataset polygon")
    d.loc[d["source"].str.lower().str.startswith("ak"), "boundary"] = "AK extension (own delineation)"
    d["region"] = [region_of(la, lo) for la, lo in zip(d["lat"], d["lon"])]
    print(f"  {len(d)} unique donors from {len(a.donor_lists)} lists")
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--assignments", default="data/protocol/basin_assignments_v4.csv")
    p.add_argument("--flags", default="data/protocol/ft_flags_v4.csv")
    p.add_argument("--folds", default="data/qc/spatial_folds_v4.csv")
    p.add_argument("--regimes", default="data/qc/regime_labels_v4.csv")
    p.add_argument("--gauge-coords", default="data/spatial/usgs_gauge_inventory.parquet")
    p.add_argument("--donor-lists", nargs="+", required=True,
                   help="the donor train/val lists the c3 backbones were trained on")
    p.add_argument("--caravan-attrs", nargs="+", default=["/uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN"],
                   help="folders searched (recursively, skipping timeseries/) for attributes_other_*.csv")
    p.add_argument("--out", default="data/protocol/basin_inventory_v4.csv")
    a = p.parse_args()

    ev, dn = eval_table(a), donor_table(a)
    inv = pd.concat([ev, dn], ignore_index=True, sort=False)
    inv["chps_forecast_point"] = ""  # fill from APRFC's list
    first = ["basin_id", "site_no", "source", "role", "status_v4", "region", "gauge_name", "lat", "lon",
             "boundary", "polygon_source", "nwis_area_km2", "fabric_area_km2", "area_km2", "pct_diff",
             "spatial_fold", "regime", "donor_lists", "chps_forecast_point"]
    cols = [c for c in first if c in inv] + [c for c in inv.columns if c not in first]
    inv = inv[cols]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    inv.to_csv(out, index=False)

    lines = [f"basin_inventory_v4  ({len(inv)} rows)  -> {out}", ""]
    if len(ev):
        lines.append("Evaluation set (AK):")
        for c in ("status_v4", "polygon_source", "regime", "spatial_fold"):
            if c in ev and ev[c].astype(str).str.len().gt(0).any():
                lines.append(f"  {c}: " + ", ".join(f"{k}={v}" for k, v in ev[c].value_counts(dropna=False).items()))
    if len(dn):
        lines.append("Donors:")
        lines.append("  by source: " + ", ".join(f"{k}={v}" for k, v in dn["source"].value_counts().items()))
        lines.append("  by region: " + ", ".join(f"{k or 'no coords'}={v}" for k, v in dn["region"].value_counts().items()))
        near = dn[dn["region"].isin(["YT", "BC/AB"])]
        lines.append(f"  donors with outlets in Yukon/BC boxes: {len(near)} "
                     "(check against Everett's test basins and test period before benchmarking)")
    Path(str(out).replace(".csv", "_summary.txt")).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
