"""Build data/qc/regime_labels_v4.csv for the 80-gauge v4 evaluation set.

- Rows for gauges already in regime_labels_v3b.csv are copied unchanged.
- Gauges missing from v3b (the 8 reinstated resolution-limit gauges) get a
  Curran & Biles label. The SFR_subclass -> regime mapping is LEARNED from the
  v3b rows with regime_source == curran_biles, so v4 uses exactly the v3b
  convention. If a subclass is unseen or maps to more than one regime, the
  script stops and lists it instead of guessing.
- regime_labels_v3b.csv is not modified.

Usage (repo root):
  python src/make_regime_labels_v4.py            # dry run: prints what it would write
  python src/make_regime_labels_v4.py --apply    # writes data/qc/regime_labels_v4.csv
"""
import sys
from pathlib import Path

import pandas as pd

V3B = Path("data/qc/regime_labels_v3b.csv")
V4_LIST = Path("data/basin_lists/v4/maritime_eval_v4.txt")
CURRAN = Path("data/attributes/flowRegime_gageAttrib_basinChar_AK_1914-2017_curran.csv")
OUT = Path("data/qc/regime_labels_v4.csv")

apply = "--apply" in sys.argv

v3b = pd.read_csv(V3B, dtype={"usgs_site_no": str})
cur = pd.read_csv(CURRAN, dtype={"site_no": str})
v4 = [l.strip() for l in V4_LIST.read_text().splitlines() if l.strip()]
v4_sites = [b.split("_")[-1] for b in v4]
print(f"v4 list: {len(v4_sites)} gauges")

# --- learn the v3b Curran convention ------------------------------------------
cb = v3b[v3b["regime_source"] == "curran_biles"].copy()
mapping = cb.groupby("subregime")["regime"].agg(lambda s: sorted(set(s)))
print("\nv3b Curran subclass -> regime convention:")
for sub, regs in mapping.items():
    print(f"  {sub}: {regs}")
hl_same = (cb["hydrograph_label"] == cb["regime"]).all()
print(f"hydrograph_label == regime on all curran_biles rows: {hl_same}")

# glacier % convention check against Curran's GLACIER column
chk = cb.merge(cur[["site_no", "GLACIER"]], left_on="usgs_site_no", right_on="site_no")
gl_ok = (chk["curran_glacier_pct"].astype(float) == chk["GLACIER"].astype(float)).all()
print(f"curran_glacier_pct == Curran GLACIER on {len(chk)} overlapping rows: {gl_ok}")

# --- assemble v4 --------------------------------------------------------------
keep = v3b[v3b["usgs_site_no"].isin(v4_sites)]
missing = [s for s in v4_sites if s not in set(keep["usgs_site_no"])]
print(f"\ncopied from v3b: {len(keep)}; missing: {len(missing)} -> {missing}")

new_rows, problems = [], []
for s in missing:
    r = cur[cur["site_no"] == s]
    if r.empty:
        problems.append(f"{s}: no Curran row (use src/label_seven.py classifier)")
        continue
    r = r.iloc[0]
    sub = r["SFR_subclass"]
    regs = mapping.get(sub)
    if regs is None or len(regs) != 1:
        problems.append(f"{s}: subclass {sub} -> {regs} (unseen or ambiguous in v3b)")
        continue
    regime = regs[0]
    new_rows.append({
        "basin_id": f"akmaritime_{s}",
        "usgs_site_no": s,
        "hydrograph_label": regime if hl_same else "",
        "regime": regime,
        "regime_source": "curran_biles",
        "p_max": "",
        "subregime": sub,
        "curran_glacier_pct": float(r["GLACIER"]),
        "low_confidence": False,
    })
    print(f"  {s} {r['station_nm']}: {sub} -> {regime} (glacier {r['GLACIER']}%)")

if problems:
    print("\nSTOP - unresolved gauges:")
    for p in problems:
        print("  " + p)
    sys.exit(1)

out = pd.concat([keep, pd.DataFrame(new_rows)], ignore_index=True)
out = out.set_index("usgs_site_no").loc[v4_sites].reset_index()[v3b.columns]
assert len(out) == len(v4_sites) == out["usgs_site_no"].nunique()

print(f"\nv4 regime counts (n = {len(out)}):")
print(out["regime"].value_counts().to_string())

if apply:
    if OUT.exists():
        sys.exit(f"{OUT} exists; move it aside first")
    out.to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")
else:
    print("\n(dry run; add --apply to write)")
