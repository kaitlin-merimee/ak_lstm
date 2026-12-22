#!/usr/bin/env python
"""
build_regime_labels.py -- one regime label per v3b evaluation gauge, with provenance.

Priority:
  1. Curran & Biles (2021)  -> regime_source = curran_biles  (+ subregime)
  2. hydrograph procedure   -> regime_source = hydrograph
  3. forcing-only classifier-> regime_source = classifier    (+ p_max)

Curran class mapping: 1 = rain, 2 = snow, 3 = melt.

    python src/build_regime_labels.py
Writes data/qc/regime_labels_v3b.csv
"""
import pandas as pd

EVAL = "data/basin_lists/v3b/maritime_eval_v3b.txt"
HYD = "data/qc/akmaritime_regime_labels_bid.csv"
CUR = "data/attributes/flowRegime_gageAttrib_basinChar_AK_1914-2017_curran.csv"
CLF = "data/qc/regime_labels_classifier.csv"
OUT = "data/qc/regime_labels_v3b.csv"
LOW_CONF = 0.60
CLASS = {1: "rain", 2: "snow", 3: "melt"}

ids = [l.strip() for l in open(EVAL) if l.strip()]
hyd = pd.read_csv(HYD).set_index("basin_id")["regime"]
cur = (pd.read_csv(CUR, dtype={"site_no": str})
         .drop_duplicates("site_no").set_index("site_no"))
clf = pd.read_csv(CLF).set_index("basin")

rows = []
for b in ids:
    s = b.split("_")[-1]
    h = hyd.get(b)
    r = {"basin_id": b, "usgs_site_no": s,
         "hydrograph_label": h if isinstance(h, str) else None}
    if s in cur.index and pd.notna(cur.loc[s, "SFR_class"]):
        c = cur.loc[s]
        r.update(regime=CLASS[int(c.SFR_class)], subregime=c.SFR_subclass,
                 regime_source="curran_biles", curran_glacier_pct=c.get("GLACIER"))
    elif isinstance(h, str):
        r.update(regime=h, regime_source="hydrograph")
    elif b in clf.index:
        r.update(regime=clf.loc[b, "regime"], regime_source="classifier",
                 p_max=clf.loc[b, "p_max"])
    else:
        r.update(regime=None, regime_source="missing")
    rows.append(r)

t = pd.DataFrame(rows)
t["low_confidence"] = (t.regime_source == "classifier") & (t.get("p_max", 1.0) < LOW_CONF)

print(f"gauges: {len(t)}")
print("\nregime:\n" + t.regime.value_counts(dropna=False).to_string())
print("\nsource:\n" + t.regime_source.value_counts().to_string())

both = t[(t.regime_source == "curran_biles") & t.hydrograph_label.notna()]
agree = (both.regime == both.hydrograph_label)
print(f"\nCurran vs hydrograph: {agree.sum()} of {len(both)} agree")
if (~agree).any():
    print("disagreements (Curran label adopted):")
    print(both[~agree][["usgs_site_no", "hydrograph_label", "regime", "subregime"]]
          .to_string(index=False))

lc = t[t.low_confidence]
if len(lc):
    print("\nlow-confidence classifier labels:")
    print(lc[["usgs_site_no", "regime", "p_max"]].to_string(index=False))

missing = t[t.regime_source == "missing"]
if len(missing):
    print("\nSTILL UNLABELLED:", missing.usgs_site_no.tolist())

t.to_csv(OUT, index=False)
print(f"\nwrote {OUT}")
