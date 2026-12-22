#!/usr/bin/env python
"""Remove duplicate gauges from the shared donor list (sharing copy only).

Two rows count as the same gauge when their outlets are within 5 km AND their areas are within 10% of each other. That keeps nearby but
distinct gauges (e.g. a tributary just above a confluence). HYSETS is kept over
GRDC when both exist. This does NOT change the training basin lists.

  python src/dedupe_share_list.py
"""
import numpy as np
import pandas as pd

MAX_KM = 5.0  # outlets this close with areas within 10% = same gauge

IN = "data/protocol/share_north_donors_v4.csv"
OUT = "data/protocol/share_north_donors_v4_dedup.csv"
DROPPED = "data/protocol/share_north_donors_v4_dropped_dups.csv"

d = pd.read_csv(IN, dtype=str)
d["_rank"] = d["source"].map({"hysets": 0, "akinterior": 1, "GRDC": 2}).fillna(3)
d = d.sort_values(["_rank", "basin_id"]).reset_index(drop=True)
lat = pd.to_numeric(d["lat"], errors="coerce")
lon = pd.to_numeric(d["lon"], errors="coerce")
area = pd.to_numeric(d["area_km2"], errors="coerce")

keep, dropped = [], []
for i in d.index:
    match = None
    if pd.notna(lat[i]) and pd.notna(lon[i]):
        for j in keep:
            if pd.isna(lat[j]):
                continue
            km = np.hypot((lat[i] - lat[j]) * 111, (lon[i] - lon[j]) * 111 * np.cos(np.radians(lat[j])))
            if km > MAX_KM:
                continue
            a0, a1 = area[j], area[i]
            if (pd.isna(a0) or pd.isna(a1)) and km <= 1.0 or \
                    pd.notna(a0) and pd.notna(a1) and abs(a1 - a0) <= 0.10 * max(a0, a1):
                match = j
                break
    if match is None:
        keep.append(i)
    else:
        dropped.append((i, d.loc[match, "basin_id"]))

out = d.loc[keep].drop(columns=["_rank"])
out.to_csv(OUT, index=False)
dr = d.loc[[i for i, _ in dropped]].drop(columns=["_rank"]).copy()
dr["duplicate_of"] = [j for _, j in dropped]
dr.to_csv(DROPPED, index=False)
print(f"{len(d)} rows -> {len(out)} kept, {len(dr)} duplicates dropped")
print(dr[["basin_id", "duplicate_of", "gauge_name", "area_km2"]].to_string(index=False))
print(f"wrote {OUT} and {DROPPED}")
