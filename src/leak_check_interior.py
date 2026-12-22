#!/usr/bin/env python
"""leak_check_interior.py - nesting check for the interior Alaska donors, which have no coordinates in Caravan.

Uses the fabric segment of each interior donor (interior_donor_inventory.parquet: site_no, seg_id) and of each
evaluation gauge (basin_assignments_v4.csv: seg_id), and walks the routing spine both ways:
  UP    donor segment is upstream of (inside the basin of) an evaluation gauge
  DOWN  donor segment is downstream of an evaluation gauge (the donor's basin contains the evaluation basin)
  SAME  donor and evaluation gauge share a segment
No geometry needed. Writes <out>/interior_hits.csv.
"""
import argparse, os, re
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--donors", default="data/basin_lists/v3b/donors_train_v3b.txt")
ap.add_argument("--prefix", default="akinterior")
ap.add_argument("--inventory", default="data/spatial/interior_donor_inventory.parquet")
ap.add_argument("--assign", default="data/protocol/basin_assignments_v4.csv")
ap.add_argument("--spine", default="data/spatial/nhm_upstream_accumulation.parquet")
ap.add_argument("--out", default="results/leak_check_interior")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
digits = lambda s: re.sub(r"^[^0-9]*", "", str(s)).strip()

don = [l.strip() for l in open(a.donors) if l.strip().lower().startswith(a.prefix)]
inv = pd.read_parquet(a.inventory)
inv["site"] = inv["site_no"].map(digits)
seg = inv.dropna(subset=["seg_id"]).drop_duplicates("site").set_index("site")["seg_id"].astype("int64").to_dict()
noseg = [d for d in don if digits(d) not in seg]
print(f"{a.prefix} donors in the training list: {len(don)}; with a fabric segment: {len(don) - len(noseg)}; without: {noseg}")
asg = pd.read_csv(a.assign, dtype=str).dropna(subset=["seg_id"])
ev = {digits(b): int(float(s)) for b, s in zip(asg["basin_id"], asg["seg_id"])}
sp = pd.read_parquet(a.spine)
down = dict(zip(sp["seg_id"].astype("int64"), sp["to_segment"].fillna(-1).astype("int64")))
known = set(down)
print(f"evaluation gauges with a segment: {len(ev)}; donor segments missing from the spine: "
      f"{[d for d in don if digits(d) in seg and seg[digits(d)] not in known]}")

def path_down(s):
    out, seen = [], set()
    while s in down and down[s] in known and down[s] not in seen:
        s = down[s]; seen.add(s); out.append(s)
    return out

ev_by_seg = {}
for g, s in ev.items():
    ev_by_seg.setdefault(s, []).append(g)
ev_down = {g: set(path_down(s)) for g, s in ev.items()}
hits = []
for d in don:
    s = seg.get(digits(d))
    if s is None:
        continue
    for g in ev_by_seg.get(s, []):
        hits.append(dict(donor=d, gauge=g, relation="SAME", donor_seg=s, gauge_seg=s))
    for t in path_down(s):                       # anything downstream of the donor
        for g in ev_by_seg.get(t, []):
            hits.append(dict(donor=d, gauge=g, relation="UP (donor inside eval basin)", donor_seg=s, gauge_seg=t))
    for g, dn in ev_down.items():                # donor downstream of an eval gauge
        if s in dn:
            hits.append(dict(donor=d, gauge=g, relation="DOWN (eval basin inside donor basin)", donor_seg=s, gauge_seg=ev[g]))
H = pd.DataFrame(hits, columns=["donor", "gauge", "relation", "donor_seg", "gauge_seg"])
H.to_csv(os.path.join(a.out, "interior_hits.csv"), index=False)
print(f"\n===== RESULT: {H['donor'].nunique()} interior donors nested with {H['gauge'].nunique()} evaluation gauges =====")
if len(H):
    asg["g"] = asg["basin_id"].map(digits)
    H = H.merge(asg[["g", "station_nm", "scored_ow", "eval_status"]], left_on="gauge", right_on="g", how="left").drop(columns="g")
    pd.set_option("display.width", 220, "display.max_colwidth", 45)
    print(H.to_string(index=False))
print(f"wrote {a.out}/interior_hits.csv")
