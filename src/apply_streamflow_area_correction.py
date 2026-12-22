"""Rescale Caravan `streamflow` (mm/d) for maritime AK gauges so it is normalised by the NWIS drainage area instead of the
fabric accumulated area.   new = old * (fabric_area / nwis_area)      [old = Q/A_fabric, new = Q/A_nwis]

SAFE BY DEFAULT: dry-run unless --apply.  Backs up every file it touches, writes a manifest, and refuses to correct the
same gauge twice.   Source of the two areas: OUT/usgs_gauges.csv (columns nhm_area_km2, nwis_area_km2; step 1).

    python apply_streamflow_area_correction.py                      # dry run: prints the plan, touches nothing
    python apply_streamflow_area_correction.py --apply              # does it
    python apply_streamflow_area_correction.py --apply --min-dev 0.05   # only gauges whose areas differ by >5%
Files rescaled (if present):  <caravan>/timeseries/csv/<ds>/<ds>_<site>.csv   and   <caravan>/timeseries/netcdf/<ds>/<ds>_<site>.nc
Manifest: <repo>/data/protocol/streamflow_area_correction_v1.csv        Backups: <caravan>/timeseries/_backup_area_correction_v1/
"""
import argparse, shutil, datetime
import numpy as np, pandas as pd
import sys as _s, pathlib as _p   # works from src/ or from src/undergrad_pkg/
for _d in (_p.Path(__file__).resolve().parent, _p.Path(__file__).resolve().parent / "undergrad_pkg"): _s.path.insert(0, str(_d))
from akh_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--apply", action="store_true"); ap.add_argument("--dataset", default="akmaritime")
ap.add_argument("--caravan-root", default=str(GROUP / "CARAVAN" / "caravan_unified"))
ap.add_argument("--min-dev", type=float, default=0.0, help="only correct gauges with |multiplier-1| >= this (default: all with both areas)")
args = ap.parse_args()
root = Path(args.caravan_root); ds = args.dataset
if not root.exists(): sys.exit(f"[ERROR] {root} not found (use --caravan-root)")
manifest = REPO / "data" / "protocol" / "streamflow_area_correction_v1.csv"
backup = root / "timeseries" / "_backup_area_correction_v1"

u = pd.read_csv(OUT / "usgs_gauges.csv", dtype={"site_no": str})
u = u[(u["model_role"] != "donor_interior_ak")].dropna(subset=["nhm_area_km2", "nwis_area_km2"]).drop_duplicates("site_no").copy()
u["multiplier"] = u["nhm_area_km2"] / u["nwis_area_km2"]
u = u[(u["multiplier"] - 1).abs() >= max(args.min_dev, 1e-6)]
done = set(pd.read_csv(manifest, dtype={"site_no": str}).query("applied")["site_no"]) if manifest.exists() else set()

rows = []
for _, r in u.iterrows():
    s = r["site_no"]; gid = f"{ds}_{s}"
    csvf = root / "timeseries" / "csv" / ds / f"{gid}.csv"; ncf = root / "timeseries" / "netcdf" / ds / f"{gid}.nc"
    rec = dict(site_no=s, gauge_id=gid, fabric_area_km2=r["nhm_area_km2"], nwis_area_km2=r["nwis_area_km2"], multiplier=round(r["multiplier"], 6),
               csv_found=csvf.exists(), nc_found=ncf.exists(), already_applied=s in done, applied=False, mean_before=np.nan, mean_after=np.nan,
               model_role=r.get("model_role"))
    if (rec["csv_found"] or rec["nc_found"]) and s not in done and args.apply:
        k = r["multiplier"]
        for f, kind in ((csvf, "csv"), (ncf, "netcdf")):
            if not f.exists(): continue
            (backup / kind / ds).mkdir(parents=True, exist_ok=True); shutil.copy2(f, backup / kind / ds / f.name)
        if csvf.exists():
            d = pd.read_csv(csvf); assert "streamflow" in d.columns, f"no streamflow column in {csvf}"
            rec["mean_before"] = float(d["streamflow"].mean()); d["streamflow"] = d["streamflow"] * k; rec["mean_after"] = float(d["streamflow"].mean())
            tmp = csvf.with_suffix(".tmp.csv"); d.to_csv(tmp, index=False); tmp.replace(csvf)   # atomic: a running job never sees a half-written file
        if ncf.exists():
            import xarray as xr
            with xr.open_dataset(ncf) as x: x = x.load()
            assert "streamflow" in x, f"no streamflow variable in {ncf}"
            x["streamflow"] = x["streamflow"] * k
            tmp = ncf.with_suffix(".tmp.nc"); x.to_netcdf(tmp); tmp.replace(ncf)
        rec["applied"] = True
    rows.append(rec)
R = pd.DataFrame(rows)
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(f"[{'APPLY' if args.apply else 'DRY RUN'}] {len(R)} gauges planned | csv found {int(R.csv_found.sum())} | netcdf found {int(R.nc_found.sum())} | already applied {int(R.already_applied.sum())}")
    print(R.sort_values("multiplier")[["site_no", "fabric_area_km2", "nwis_area_km2", "multiplier", "csv_found", "nc_found", "already_applied", "applied"]].round(3).head(40).to_string(index=False))
    miss = R[~R.csv_found & ~R.nc_found]
    if len(miss): print(f"\n[warn] no timeseries file for {len(miss)} gauges: {miss.site_no.tolist()[:12]}")
if args.apply:
    manifest.parent.mkdir(parents=True, exist_ok=True)
    R["applied_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"); R["note"] = "streamflow rescaled by fabric_area/nwis_area (obs now Q/A_nwis)"
    if manifest.exists():
        old = pd.read_csv(manifest, dtype={"site_no": str}); R = pd.concat([old[~old.site_no.isin(R[R.applied].site_no)], R[R.applied]], ignore_index=True)
    else: R = R[R.applied]
    R.to_csv(manifest, index=False); print(f"\n[done] manifest: {manifest}\n       backups: {backup}")
else:
    print("\nNothing was changed. Re-run with --apply to rescale (backups + manifest are written automatically).")
