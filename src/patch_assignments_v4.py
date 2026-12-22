"""Create src/build_basin_assignments_v4.py from build_basin_assignments.py.

Every edit is an exact string replacement that must match exactly once, so a
mismatch stops the patch instead of silently producing a wrong script.
The original script is not modified.

Changes:
  - EVAL / LAB / FOLDS / OUT -> v4 files; new POLY constant (polygon rule v1)
  - FIXED reasons for the four polygon-rule exclusions
  - the four excluded gauges are forced into the table even if absent from BASE
  - polygon_source joined from basin_polygon_rule_v1.csv
  - checks before writing: 80 evaluated, no UNKNOWN reasons, every evaluated
    gauge has a polygon_source, protocol counts printed against expected

Usage (repo root):
  python src/patch_assignments_v4.py
  python src/build_basin_assignments_v4.py
"""
from pathlib import Path

SRC = Path("src/build_basin_assignments.py")
DST = Path("src/build_basin_assignments_v4.py")

POLY_REASON = "polygon_rule_v1: fabric >10% off NWIS; no USGS reference polygon within 10%"

EDITS = [
    ('EVAL = "data/basin_lists/v3b/maritime_eval_v3b.txt"',
     'EVAL = "data/basin_lists/v4/maritime_eval_v4.txt"'),
    ('LAB = "data/qc/regime_labels_v3b.csv"',
     'LAB = "data/qc/regime_labels_v4.csv"'),
    ('FOLDS = "data/qc/spatial_folds_v3b.csv"',
     'FOLDS = "data/qc/spatial_folds_v4.csv"'),
    ('OUT = "data/protocol/basin_assignments_v3b.csv"',
     'OUT = "data/protocol/basin_assignments_v4.csv"\n'
     'POLY = "data/protocol/basin_polygon_rule_v1.csv"\n'
     'NEW_EXCL = ["15057596", "15087300", "15209700", "15106970"]'),
    ('ids = sorted(set(base) | ev)',
     'ids = sorted(set(base) | ev | {f"akmaritime_{s}" for s in NEW_EXCL})'),
    ('         "15011880": "no_data_in_scoring_window (record ends 1984)"}',
     '         "15011880": "no_data_in_scoring_window (record ends 1984)",\n'
     f'         "15057596": "{POLY_REASON} (Gustavus; excluded for now, DEM delineation could restore)",\n'
     f'         "15087300": "{POLY_REASON}",\n'
     f'         "15209700": "{POLY_REASON} (WF Kennicott)",\n'
     f'         "15106970": "{POLY_REASON} (0.5 km2 basin)"}}'),
    ('# ---------------------------------------------------------------- write + summary',
     '''# ---------------------------------------------------------------- polygon rule v1
pr = pd.read_csv(POLY, dtype=str)
site_col = next((c for c in ["usgs_site_no", "site_no", "gauge_id", "basin_id"]
                 if c in pr.columns), None)
assert site_col, f"no site column in {POLY}; columns: {list(pr.columns)}"
assert "polygon_source" in pr.columns, f"polygon_source missing; columns: {list(pr.columns)}"
pr["usgs_site_no"] = pr[site_col].str.split("_").str[-1]
pr = pr.drop_duplicates("usgs_site_no").set_index("usgs_site_no")
t["polygon_source"] = t.usgs_site_no.map(pr["polygon_source"])

# ---------------------------------------------------------------- v4 checks
evd = t.eval_status == "evaluated"
assert set(t.loc[evd, "basin_id"]) == ev, "evaluated set != v4 list"
assert evd.sum() == 80, f"expected 80 evaluated, got {evd.sum()}"
assert not (t.exclusion_reason == "UNKNOWN -- check").any(), \\
    t.loc[t.exclusion_reason == "UNKNOWN -- check", "usgs_site_no"].tolist()
nopoly = t.loc[evd & t.polygon_source.isna(), "usgs_site_no"].tolist()
assert not nopoly, f"evaluated gauges with no polygon_source: {nopoly}"
for s in NEW_EXCL:
    assert t.loc[t.usgs_site_no == s, "eval_status"].eq("excluded").all(), s
loo = t.ft_train_eligible & t.scored_ow
short = t.scored_ow & ~t.ft_train_eligible
for name, got, exp in [("eligible", t.ft_train_eligible.sum(), 74),
                       ("scored (open water)", t.scored_ow.sum(), 48),
                       ("LOO targets", loo.sum(), 42),
                       ("short-record", short.sum(), 6),
                       ("scored rain", (t.scored_ow & (t.regime == "rain")).sum(), 4)]:
    print(f"{name:22s} {got:3d}  (expected {exp}){'' if got == exp else '  <-- MISMATCH'}")
print("short-record gauges:", t.loc[short, "usgs_site_no"].tolist())
print("polygon_source:", t.loc[evd, "polygon_source"].value_counts().to_dict())
print("scored by regime:", t.loc[t.scored_ow, "regime"].value_counts().to_dict())

# ---------------------------------------------------------------- write + summary'''),
]

text = SRC.read_text()
for old, new in EDITS:
    n = text.count(old)
    assert n == 1, f"expected 1 match, found {n}: {old[:70]!r}"
    text = text.replace(old, new)

if DST.exists():
    raise SystemExit(f"{DST} exists; move it aside first")
DST.write_text(text)
print(f"wrote {DST} ({len(EDITS)} edits)")
