"""Add the columns that make basin_assignments_v3b.csv self-explanatory. The frozen v3b file is NOT modified.

    python annotate_basin_assignments.py
Reads : data/protocol/basin_assignments_v3b.csv (frozen) + OUT/usgs_gauges.csv, basin_vs_usgs_reference.csv, snap_check.csv
Writes: data/protocol/basin_assignments_v3b_annotated.csv  (all original columns first, unchanged; new columns appended)
        data/protocol/basin_assignments_v3b_columns.csv    (one-line description of every column)
Options: --min-obs N   minimum scoring-window days for a gauge to count as a supplementary 'candidate' (default 1000; set YOUR rule)
"""
import argparse
import numpy as np, pandas as pd
import sys as _s, pathlib as _p   # works from src/ or from src/undergrad_pkg/
for _d in (_p.Path(__file__).resolve().parent, _p.Path(__file__).resolve().parent / "undergrad_pkg"): _s.path.insert(0, str(_d))
from akh_common import *

ap = argparse.ArgumentParser(); ap.add_argument("--min-obs", type=int, default=1000); args = ap.parse_args()
PR = REPO / "data" / "protocol"
A = pd.read_csv(PR / "basin_assignments_v3b.csv", dtype={"usgs_site_no": str})
orig_cols = list(A.columns)
sid = pick(A, ["usgs_site_no"], "usgs_site_no")
U = pd.read_csv(OUT / "usgs_gauges.csv", dtype={"site_no": str}).drop_duplicates("site_no").set_index("site_no")
def opt(name):
    p = OUT / name
    return pd.read_csv(p, dtype={"site_no": str}).drop_duplicates("site_no").set_index("site_no") if p.exists() else None
V, S = opt("basin_vs_usgs_reference.csv"), opt("snap_check.csv")
site = A[sid]

# ---- areas + target normalisation ----
fab = pick(A, ["nhm_area_km2"], "fabric area", False); nw = pick(A, ["nwis_area_km2"], "nwis area", False)
A["fabric_area_km2"] = A[fab] if fab else site.map(U["nhm_area_km2"])
A["nwis_area_km2_used"] = A[nw] if nw else site.map(U["nwis_area_km2"])
A["obs_multiplier"] = (A["fabric_area_km2"] / A["nwis_area_km2_used"]).round(4)
A["area_normalisation"] = "NWIS drainage area (streamflow_area_correction_v1); v3b as first built used fabric accumulated area"
A["area_direction"] = np.select([A["obs_multiplier"] > 1.05, A["obs_multiplier"] < 0.95], ["fabric_larger_than_nwis", "fabric_smaller_than_nwis"], default="match_within_5pct")
pc = pick(A, ["pct_diff"], "pct_diff", False)
pd_ = A[pc] if pc else (A["obs_multiplier"] - 1) * 100
A["area_flag_tier"] = np.select([pd_ > 100, pd_ > 10, pd_ < -10], ["excluded_over_100pct", "flagged_retained_10_to_100pct", "under_delineated_flagged_retained"], default="ok_within_10pct")

# ---- evaluation set label ----
st = pick(A, ["eval_status"], "eval_status", False); rs = pick(A, ["exclusion_reason"], "exclusion_reason", False)
reason = A[rs].astype(str) if rs else pd.Series("", index=A.index)
A["eval_set"] = np.select([A[st].astype(str).str.lower().eq("evaluated") if st else False, reason.str.contains("resolution", case=False)],
                          ["core_75", "excluded_fabric_resolution_limit"], default="excluded_other")

# ---- USGS-published basin comparison + segment check ----
if V is not None:
    A["usgs_ref_available"] = site.isin(V.index)
    for c, n in (("ref_area_km2", "usgs_ref_area_km2"), ("iou", "usgs_ref_iou"), ("overlap_tier", "usgs_ref_overlap_tier")):
        A[n] = site.map(V[c]) if c in V else np.nan
else: A["usgs_ref_available"] = False
if S is not None:
    A["snap_verdict"] = site.map(S["snap_verdict"]); A["better_nearby_segment_id"] = np.where(A["snap_verdict"].eq("wrong_segment_candidate_fits_area"), site.map(S["best_area_seg_id"]), np.nan)

# ---- coordinates ----
A["lat_nwis"] = site.map(U["lat"]).round(6); A["lon_nwis"] = site.map(U["lon"]).round(6)
A["coord_note"] = "lat/lon in v3b were snapped onto NHM segments (km from the gauge); use lat_nwis/lon_nwis for gauge location"

# ---- supplementary true-basin candidates (screening is YOUR rule: --min-obs is a placeholder threshold) ----
no = pick(A, ["n_obs_all"], "n_obs_all", False)
if no:
    cand = A["eval_set"].eq("excluded_fabric_resolution_limit")
    A["supplementary_status"] = np.select(
        [cand & ~A["usgs_ref_available"], cand & (A[no] >= args.min_obs), cand & (A[no] > 0), cand], ["no_usgs_polygon", "candidate", "short_record_in_window", "no_obs_in_scoring_window"], default="")
A["transboundary_or_underdelineated_flag"] = A["obs_multiplier"] < 0.90
A.to_csv(PR / "basin_assignments_v3b_annotated.csv", index=False)

# ---- column dictionary ----
D = {"basin_id": "Caravan gauge id (akmaritime_<usgs site no>)", "usgs_site_no": "USGS site number", "station_nm": "NWIS station name",
     "lat": "SNAPPED point (on an NHM segment) - NOT the gauge location; see lat_nwis", "lon": "SNAPPED point - see lon_nwis", "seg_id": "NHM fabric segment the gauge was assigned to (from the fabric's gauge POI)",
     "nhm_area_km2": "fabric accumulated area of seg_id (km2)", "nwis_area_km2": "NWIS drainage area (km2)", "pct_diff": "(fabric - NWIS)/NWIS x 100", "area_qc_flag": "delineation QC flag from gauge_area_qc",
     "eval_status": "evaluated or excluded", "exclusion_reason": "why excluded (blank if evaluated)", "regime": "flow regime label", "subregime": "flow sub-regime label", "regime_source": "where the regime label came from",
     "regime_low_confidence": "regime label flagged low confidence", "n_obs_all": "daily observations in the scoring window (2010-10-01 to 2024-09-30)", "n_obs_ow": "open-water-season observations in the window",
     "n_obs_train": "observations in the training window", "ft_train_eligible": "eligible for fine-tuning", "tier2_record_10yr": "has >=10 years of record", "scored_all": "included in all-season scoring", "scored_ow": "included in open-water scoring",
     "river_system": "river-system id used to build spatial folds", "Kfold_group": "spatial fold (1-5)", "unseen": "pending",
     "fabric_area_km2": "NHM fabric accumulated upstream area of the gauge's segment (what the polygon covers)", "nwis_area_km2_used": "USGS-reported drainage area (NWIS drain_area_va, km2)",
     "obs_multiplier": "fabric_area / nwis_area = factor streamflow_obs (mm/d) must be multiplied by to be Q/A_nwis; >1 fabric too large, <1 fabric too small",
     "area_normalisation": "which area converts discharge to mm/d in the corrected dataset", "area_direction": "fabric vs NWIS area within +-5%, larger or smaller",
     "area_flag_tier": "protocol tier: excluded >+100%; flagged but retained 10-100%; under-delineated retained; ok within 10%",
     "eval_set": "core_75 (evaluated) | excluded_fabric_resolution_limit (nine) | excluded_other", "usgs_ref_available": "USGS-published basin polygon exists for this gauge (Curran 2024, doi:10.5066/P13TMJUP)",
     "usgs_ref_area_km2": "area of the USGS-published polygon", "usgs_ref_iou": "overlap (intersection/union) of our polygon with the USGS polygon", "usgs_ref_overlap_tier": "iou>=0.9 good, 0.7-0.9 fair, 0.4-0.7 poor, <0.4 failed",
     "snap_verdict": "06_snap_zoom verdict: is the fabric segment the right stream for this gauge's area", "better_nearby_segment_id": "nearby NHM segment whose upstream area fits the USGS area better (check before using)",
     "lat_nwis": "gauge latitude, unmodified NWIS", "lon_nwis": "gauge longitude, unmodified NWIS", "coord_note": "warning that lat/lon (v3b) are snapped, not the gauge location",
     "supplementary_status": "for the nine: candidate / short_record_in_window / no_obs_in_scoring_window / no_usgs_polygon (threshold = --min-obs, set to protocol rule)",
     "transboundary_or_underdelineated_flag": "fabric area >10% smaller than NWIS area - basin probably missing upstream area (transboundary or glacier divide)"}
rows = [(c, "original v3b column" if c in orig_cols else "added by annotate_basin_assignments.py", D.get(c, "TVT fold flag (original v3b column)" if str(c).startswith("TVT_Flag") else "")) for c in A.columns]
pd.DataFrame(rows, columns=["column", "origin", "description"]).to_csv(PR / "basin_assignments_v3b_columns.csv", index=False)
print(f"[done] {len(A)} rows, {len(A.columns)} columns ({len(A.columns) - len(orig_cols)} added) -> {PR/'basin_assignments_v3b_annotated.csv'}")
print(A["eval_set"].value_counts().to_string()); print(A["area_flag_tier"].value_counts().to_string())
if "supplementary_status" in A: print(A.loc[A["eval_set"] == "excluded_fabric_resolution_limit", ["usgs_site_no", "n_obs_all", "usgs_ref_available", "supplementary_status"]].to_string(index=False))
