#!/usr/bin/env python
"""field_points.py -- one outlet point per 2026 ADCP measurement (step 1 of the field-site forward runs).

Point source, in order: data/field2026/manual_points.csv (you) > ADCP GPS (median GGA fix over the transects) >
i-gauge point (MASTER_field_locations.csv). Sites measured at a USGS gauge we already model need no new basin: they
keep their akmaritime_ ID and the polygon of record.
GPS is used only with >= 30 fixes that agree within 1 km. It is also compared with the i-gauge point, so a wrong
i-gauge match shows up as a large distance.

  python src/field_points.py        # -> data/field2026/field_points.csv + unresolved_points.csv
Sites in unresolved_points.csv need a lat/lon from you: copy those rows to manual_points.csv, fill lat, lon and
source, and rerun. Optional columns there: seg_id (force the fabric segment), ref_area_km2 (known drainage area).
"""
import argparse
import re
import struct
from pathlib import Path

import numpy as np
import pandas as pd

G2 = "/uufs/chpc.utah.edu/common/home/johnsonrc-group2"
# measurements made at a gauge we already model (folder -> USGS number)
AT_GAUGE = {"15258000_0": "15258000", "15266300_0": "15266300", "15281000_0": "15281000",
            "GulkanaRiver_152002280_0": "15200280", "15052900-MendenhallR_0": "15052500",
            "15056210_0": "15056210", "15056560_0": "15056560"}
# Copper: the folder holds two sections 21 km apart. Both .mmt files take the discharge from transects 005-007.
USE = {"Copper Ungauged_0": ("_005_", "_006_", "_007_")}
SAME_M = 500  # a site this close to a measurement made at a modelled gauge uses that gauge's basin


def pd0_of(d):
    """PD0 files that locate a site: all of them, except where USE names the transects behind the discharge."""
    fs = sorted(d.glob("*.PD0"))
    return [f for f in fs if any(k in f.name for k in USE[d.name])] if d.name in USE else fs


def nmea_gga(path):
    """All GGA fixes in a WinRiver II .PD0 (ASCII NMEA in 0x2022 blocks; same layout adcp_bathy.py reads)."""
    b, out, i = Path(path).read_bytes(), [], 0
    n = len(b)
    while i < n - 6:
        if b[i] == 0x7F and b[i + 1] == 0x7F:
            L = struct.unpack_from("<H", b, i + 2)[0]
            if L > 6 and i + L + 2 <= n and (sum(b[i:i + L]) & 0xFFFF) == struct.unpack_from("<H", b, i + L)[0]:
                e = b[i:i + L]
                offs = struct.unpack_from(f"<{e[5]}H", e, 6)
                for k, o in enumerate(offs):
                    blk = e[o:offs[k + 1] if k + 1 < len(offs) else len(e)]
                    if len(blk) > 14 and struct.unpack_from("<H", blk, 0)[0] == 0x2022:
                        s = blk[14:].split(b"\0")[0].decode("ascii", "ignore")
                        m = re.search(r"\$..GGA,[^,]*,(\d{4}\.\d+),([NS]),(\d{5}\.\d+),([EW]),([1-9])", s)
                        if m:
                            la, lo = float(m[1]), float(m[3])
                            la = (la // 100 + la % 100 / 60) * (1 if m[2] == "N" else -1)
                            lo = (lo // 100 + lo % 100 / 60) * (1 if m[4] == "E" else -1)
                            if 50 < la < 72 and -180 < lo < -125:
                                out.append((la, lo))
                i += L + 2
                continue
        i += 1
    return out


def dist_m(la1, lo1, la2, lo2):
    k = np.pi / 180
    return 6371000 * np.hypot((la2 - la1) * k, (lo2 - lo1) * k * np.cos((la1 + la2) / 2 * k))


def col(df, *names):
    low = {c.lower(): c for c in df.columns}
    for x in names:
        if x in low:
            return low[x]
    raise SystemExit(f"none of {names} in columns {list(df.columns)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adcp", default=f"{G2}/alaska_data/field2026/adcp")
    ap.add_argument("--master", default="data/gis_exports/MASTER_field_locations.csv")
    ap.add_argument("--out", default="data/field2026")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    mst = pd.read_csv(a.master, dtype=str)
    mid, mla, mlo = col(mst, "site_id", "lid"), col(mst, "lat", "latitude"), col(mst, "lon", "longitude")
    ig = {str(r[mid]).upper(): (float(r[mla]), float(r[mlo])) for _, r in mst.iterrows() if pd.notna(r[mla])}
    mf = out / "manual_points.csv"
    man = pd.read_csv(mf, dtype={"folder": str}).set_index("folder") if mf.exists() else pd.DataFrame()

    rows = []
    for d in sorted({p.parent for p in Path(a.adcp).rglob("*.mmt")}):
        name = d.name
        fx = [x for f in pd0_of(d) for x in nmea_gga(f)]
        g = np.array(fx) if fx else np.empty((0, 2))
        la, lo = np.median(g, axis=0) if len(g) else (np.nan, np.nan)
        spread = float(np.percentile(dist_m(la, lo, g[:, 0], g[:, 1]), 90)) if len(g) else np.nan
        gps_ok = len(g) >= 30 and spread < 1000
        m = re.match(r"([A-Z]{3}A2)", name)
        ip = ig.get(m[1]) if m else None
        r = dict(folder=name, basin_id="akfield_" + re.sub(r"(_0$|[^A-Za-z0-9])", "", name), lat=np.nan, lon=np.nan, source="", gps_lat=la if gps_ok else np.nan, gps_lon=lo if gps_ok else np.nan,
                 gps_fixes=len(g), gps_spread_p90_m=spread,
                 gps_to_igauge_m=dist_m(la, lo, *ip) if gps_ok and ip else np.nan, seg_id=np.nan, ref_area_km2=np.nan)
        if name in AT_GAUGE:
            r.update(basin_id="akmaritime_" + AT_GAUGE[name], source="usgs_gauge")
        elif name in man.index and pd.notna(man.loc[name, "lat"]):
            q = man.loc[name]
            r.update(lat=q.lat, lon=q.lon, source="manual: " + str(q.get("source", "")), seg_id=q.get("seg_id"),
                     ref_area_km2=q.get("ref_area_km2"))
        elif gps_ok:
            r.update(lat=la, lon=lo, source="adcp_gps")
        elif ip:
            r.update(lat=ip[0], lon=ip[1], source="igauge")
        rows.append(r)
    xf = out / "extra_measurements.csv"            # measurements with no folder of their own
    if xf.exists():
        for _, q in pd.read_csv(xf).iterrows():
            rows.append(dict(folder=q.folder, basin_id="akfield_" + re.sub(r"[^A-Za-z0-9]", "", q.folder), lat=q.lat, lon=q.lon, source="extra"))
    t = pd.DataFrame(rows)
    if t.empty:
        raise SystemExit(f"no .mmt files under {a.adcp}")
    for _, g in t[(t.source == "usgs_gauge") & t.gps_lat.notna()].iterrows():
        m = (t.source == "adcp_gps") & (dist_m(t.lat, t.lon, g.gps_lat, g.gps_lon) < SAME_M)
        for i in t.index[m]:
            print(f"{t.folder[i]} is {dist_m(t.lat[i], t.lon[i], g.gps_lat, g.gps_lon):.0f} m from {g.folder}: using {g.basin_id}")
            t.loc[i, ["basin_id", "source"]] = [g.basin_id, "usgs_gauge (same place)"]
            t.loc[i, ["lat", "lon"]] = np.nan
    dup = t.basin_id.duplicated(keep=False) & t.basin_id.str.startswith("akfield_")
    if dup.any():
        raise SystemExit(f"duplicate basin IDs: {t[dup].folder.tolist()}")
    t.to_csv(out / "field_points.csv", index=False)
    u = t[t.source == ""]
    u[["folder"]].assign(lat="", lon="", source="", seg_id="", ref_area_km2="").to_csv(out / "unresolved_points.csv", index=False)
    with pd.option_context("display.width", 200):
        print(t.drop(columns=["seg_id", "ref_area_km2", "gps_lat", "gps_lon"]).round(4).to_string(index=False))
    print(f"\n{len(t)} measurements; {t.basin_id.str.startswith('akmaritime_').sum()} at modelled gauges; {len(u)} with NO point: {u.folder.tolist()}")
    far = t[t.gps_to_igauge_m > 500]
    if len(far):
        print("GPS more than 500 m from the i-gauge point, check:", far.folder.tolist())


if __name__ == "__main__":
    main()
