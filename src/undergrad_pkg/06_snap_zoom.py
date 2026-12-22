"""Step 6 - did the fabric put each gauge on the RIGHT stream? (separate from the big maps; nothing is regenerated)

For every USGS gauge it finds the NHM segments near the gauge, compares each segment's upstream area with the USGS
drainage area, and reports whether a different nearby segment would fit the area better (= wrong-stream snap) or whether
NO nearby segment is small enough (= a tributary the fabric does not resolve). Then it draws zoomed-in maps of the gauge,
the POI, the candidate segments and the MERIT flowlines for the gauges that need a look.

    python 06_snap_zoom.py                 # CSV for ALL gauges; zoom maps for resolution-limit + flagged-retained gauges
    python 06_snap_zoom.py --plot-all      # zoom maps for every gauge
    python 06_snap_zoom.py --sites 15106970 15106920 --basemap topo
Needs steps 1, 3, 4 already run. Output: OUT/snap_check.csv and OUT/figs_zoom/zoom_<site>.png
"""
import argparse, textwrap
import numpy as np, pandas as pd, geopandas as gpd, pyogrio
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from shapely.geometry import box
from akh_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--sites", nargs="*"); ap.add_argument("--plot-all", action="store_true")
ap.add_argument("--basemap", default="imagery", choices=["imagery", "topo", "osm", "none"])
ap.add_argument("--radius-m", type=float, default=600.0, help="candidate-segment search radius around the gauge")
ap.add_argument("--dpi", type=int, default=170)
args = ap.parse_args()
paths = P(); CRS = "EPSG:3338"; pkg = OUT / "ak_handoff_package.gpkg"
FIG = OUT / "figs_zoom"; FIG.mkdir(exist_ok=True)

gauges = gpd.read_file(pkg, layer="usgs_gauges").to_crs(CRS)
pois = gpd.read_file(pkg, layer="hydrofabric_pois").to_crs(CRS)
segs = gpd.read_file(pkg, layer="hydrofabric_segments").to_crs(CRS)
chk = pd.read_csv(OUT / "poi_placement_check.csv", dtype={"site_no": str})
bas = gpd.read_file(pkg, layer="basins")
chk = chk[chk["site_no"].isin(set(bas.loc[bas["site_type"] == "usgs_gauge", "site_id"].astype(str)))].copy()   # interior donors etc. have no polygon / spine
ug = pd.read_csv(OUT / "usgs_gauges.csv", dtype={"site_no": str})
acol = pick(segs, ["upstream_area_km2"], "upstream_area_km2 on segments")
segs["seg_id"] = pd.to_numeric(segs["seg_id"]).astype("int64"); set_seg = set(segs["seg_id"])
refpath = None
if paths["fabric"]:
    c = list(paths["fabric"].parent.glob("[Rr]eference_19.gpkg")); refpath = c[0] if c else None
ref_fl = None
if refpath:
    ref_fl = next((l for l, _ in pyogrio.list_layers(refpath) if "flowline" in l.lower()), None)

def read_ref(ext):
    if not ref_fl: return None
    info = pyogrio.read_info(refpath, layer=ref_fl)
    bb = gpd.GeoSeries([box(*ext)], crs=CRS).to_crs(info["crs"]).total_bounds
    g = gpd.read_file(refpath, layer=ref_fl, bbox=tuple(bb))
    return g.to_crs(CRS) if len(g) else None

# ---------- 1. candidate analysis for every gauge ----------
rows, cand_store = [], {}
for _, r in chk.iterrows():
    site = r["site_no"]; gg = gauges[gauges["site_no"] == site]
    if gg.empty: continue
    g = gg.iloc[0].geometry; A = r["usgs_area_km2"]
    near = segs[segs.distance(g) <= args.radius_m].copy()
    near["dist_m"] = near.distance(g); near["up_km2"] = near[acol]; near["ratio"] = near["up_km2"] / A if pd.notna(A) and A > 0 else np.nan
    near = near.sort_values("dist_m"); cand_store[site] = near
    ps = r.get("poi_segment_id"); has = pd.notna(ps) and int(ps) in set_seg
    if pd.notna(ps) and not has: ps = np.nan
    rec = dict(site_no=site, group=r["group"], usgs_area_km2=A, poi_segment_id=ps, n_candidate_segments=len(near))
    if has:
        pr = near[near["seg_id"] == int(ps)]
        rec["poi_seg_upstream_km2"] = float(pr["up_km2"].iloc[0]) if len(pr) else float(segs.loc[segs["seg_id"] == int(ps), acol].iloc[0])
        rec["poi_seg_ratio_to_usgs"] = rec["poi_seg_upstream_km2"] / A if pd.notna(A) and A > 0 else np.nan
        rec["gauge_to_poi_seg_m"] = float(segs.loc[segs["seg_id"] == int(ps)].distance(g).iloc[0])
    if len(near):
        rec["nearest_seg_id"] = int(near.iloc[0]["seg_id"]); rec["nearest_seg_dist_m"] = float(near.iloc[0]["dist_m"])
        rec["nearest_is_poi_seg"] = bool(has and int(near.iloc[0]["seg_id"]) == int(ps))
        if near["ratio"].notna().any():
            b = near.loc[(np.log(near["ratio"].clip(lower=1e-6))).abs().idxmin()]
            rec.update(best_area_seg_id=int(b["seg_id"]), best_area_seg_ratio=float(b["ratio"]), best_area_seg_dist_m=float(b["dist_m"]),
                       smallest_candidate_ratio=float(near["ratio"].min()))
    pr_ = rec.get("poi_seg_ratio_to_usgs", np.nan)
    if pd.notna(pr_) and abs(pr_ - 1) <= 0.10: v = "area_ok"
    elif rec.get("best_area_seg_id") is not None and has and rec["best_area_seg_id"] != int(ps) and abs(rec["best_area_seg_ratio"] - 1) <= 0.25:
        v = "wrong_segment_candidate_fits_area"
    elif pd.notna(rec.get("smallest_candidate_ratio", np.nan)) and rec["smallest_candidate_ratio"] > 1.25: v = "no_nearby_segment_small_enough (tributary/headwater unresolved)"
    else: v = "unclear"
    rec["snap_verdict"] = v; rows.append(rec)
R = pd.DataFrame(rows); R.to_csv(OUT / "snap_check.csv", index=False)
print("[ok] snap_check.csv:", len(R), "gauges")
print(R.groupby(["group", "snap_verdict"]).size().to_string())

# ---------- 2. zoom maps ----------
def basemap(ax):
    if args.basemap == "none": return False
    try:
        import contextily as cx
        src = {"imagery": cx.providers.Esri.WorldImagery, "topo": cx.providers.Esri.WorldTopoMap, "osm": cx.providers.OpenStreetMap.Mapnik}[args.basemap]
        xl, yl = ax.get_xlim(), ax.get_ylim(); cx.add_basemap(ax, crs=CRS, source=src, attribution_size=6, zorder=0)
        ax.set_xlim(xl); ax.set_ylim(yl); return True
    except Exception as e:
        print(f"[warn] basemap failed ({e.__class__.__name__}) - plain background"); return False

def nice_len(w):
    for L in (5000, 2000, 1000, 500, 200, 100, 50, 20, 10):
        if L <= 0.28 * w: return L
    return 10

def zoom(site):
    rec = R[R["site_no"] == site].iloc[0]; g = gauges[gauges["site_no"] == site].iloc[0].geometry
    ph = pois[pois["type_gages"].astype(str).str.contains(site, regex=False)]; p = ph.iloc[0].geometry if len(ph) else None
    near = cand_store[site]
    d = max(g.distance(p) if p is not None else 0, near["dist_m"].max() if len(near) else 0, 150)
    half = max(d * 1.25, 350); cx_, cy_ = (g.x + (p.x if p is not None else g.x)) / 2, (g.y + (p.y if p is not None else g.y)) / 2
    ext = (cx_ - half, cy_ - half, cx_ + half, cy_ + half)
    fig = plt.figure(figsize=(12.5, 7.2)); ax = fig.add_axes([0.01, 0.02, 0.56, 0.96]); ax.set_xlim(ext[0], ext[2]); ax.set_ylim(ext[1], ext[3])
    ax.set_aspect("equal"); ax.set_facecolor("#d9d9d9"); got = basemap(ax)
    rf = read_ref(ext)
    if rf is not None: rf.plot(ax=ax, color="#7fdfff", linewidth=1.6, zorder=3)
    cols = ["#ff9f1c", "#b388ff", "#ffd54f", "#ff80ab", "#a5d6a7"]
    ps = rec["poi_segment_id"]
    for i, (_, s) in enumerate(near.iterrows()):
        isp = pd.notna(ps) and int(s["seg_id"]) == int(ps)
        gpd.GeoSeries([s.geometry], crs=CRS).plot(ax=ax, color="#1f4fff" if isp else cols[i % len(cols)], linewidth=4 if isp else 3, zorder=5)
        lp = s.geometry.interpolate(s.geometry.project(g))
        ax.annotate(f"seg {int(s['seg_id'])}\n{s['up_km2']:.1f} km²", (lp.x, lp.y), xytext=(6, 6), textcoords="offset points", fontsize=8, zorder=12,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    if p is not None:
        ax.plot([g.x, p.x], [g.y, p.y], color="black", lw=1.2, ls=(0, (3, 2)), zorder=7)
        ax.scatter(p.x, p.y, marker="^", s=170, c="#00e676", ec="black", lw=1.2, zorder=9)
    ax.scatter(g.x, g.y, marker="*", s=450, c="#ff1744", ec="black", lw=1.2, zorder=10)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel(""); W = 2 * half; L = nice_len(W); x0, y0 = ext[0] + 0.04 * W, ext[1] + 0.05 * W
    ax.add_patch(Rectangle((x0 - 0.01 * W, y0 - 0.02 * W), L + 0.06 * W, 0.075 * W, fc="white", ec="none", alpha=0.75, zorder=11))
    ax.add_patch(Rectangle((x0, y0 + 0.012 * W), L / 2, 0.012 * W, fc="black", ec="black", zorder=12))
    ax.add_patch(Rectangle((x0 + L / 2, y0 + 0.012 * W), L / 2, 0.012 * W, fc="white", ec="black", zorder=12))
    ax.text(x0 + L / 2, y0 + 0.032 * W, f"{L/1000:g} km" if L >= 1000 else f"{L:g} m", ha="center", va="bottom", fontsize=9, zorder=13)
    t = gpd.GeoSeries([g], crs=CRS).to_crs(4326).iloc[0]; a = gpd.GeoSeries(gpd.points_from_xy([t.x, t.x], [t.y, t.y + 0.01]), crs=4326).to_crs(CRS)
    u = np.array([a.iloc[1].x - a.iloc[0].x, a.iloc[1].y - a.iloc[0].y]); u /= np.linalg.norm(u); tail = np.array([0.92, 0.84]); head = tail + 0.10 * u
    ax.annotate("", xy=head, xytext=tail, xycoords="axes fraction", textcoords="axes fraction", arrowprops=dict(arrowstyle="-|>", color="black", lw=2, mutation_scale=18), zorder=13)
    ax.text(*(head + 0.035 * u), "N", transform=ax.transAxes, ha="center", va="center", fontsize=13, fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8), zorder=13)
    nm = ug.loc[ug["site_no"] == site, "nwis_name"].iloc[0] if "nwis_name" in ug.columns else ""
    f = lambda v, fmt="{:.2f}": "n/a" if v is None or pd.isna(v) else fmt.format(v)
    tbl = "\n".join(f"seg {int(s['seg_id']):>6}  {s['dist_m']:6.0f} m  {s['up_km2']:9.1f} km²  x{s['ratio']:.2f}" + ("  <- POI seg" if pd.notna(ps) and int(s['seg_id']) == int(ps) else "")
                    for _, s in near.head(10).iterrows())
    txt = (f"USGS {site}\n{textwrap.fill(str(nm), 38)}\n\nUSGS drainage area: {f(rec['usgs_area_km2'], '{:.2f}')} km²\n"
           f"group: {rec['group']}\nverdict:\n{textwrap.fill(rec['snap_verdict'], 40)}\n\n"
           f"Candidate NHM segments within {args.radius_m:.0f} m of the gauge\n(distance | upstream area | ratio to USGS area):\n{tbl}\n\n"
           f"A segment with ratio ~1.0 would be the right stream.\nIf every ratio is well above 1, the fabric has no\nsegment small enough for this gauge.")
    fig.text(0.59, 0.97, txt, va="top", ha="left", fontsize=8.6, family="monospace")
    fig.legend(handles=[Line2D([], [], color="#1f4fff", lw=4, label="NHM segment the POI sits on"), Line2D([], [], color="#ff9f1c", lw=3, label="other nearby NHM segments"),
                        Line2D([], [], color="#7fdfff", lw=2, label="MERIT reference flowlines"),
                        Line2D([], [], marker="*", color="w", mfc="#ff1744", mec="k", ms=14, label="USGS gauge (true location)"),
                        Line2D([], [], marker="^", color="w", mfc="#00e676", mec="k", ms=10, label="fabric POI")], loc="lower left", bbox_to_anchor=(0.59, 0.01), fontsize=8.5, frameon=False)
    out = FIG / f"zoom_{site}.png"; fig.savefig(out, dpi=args.dpi); plt.close(fig); print(f"[ok] {out}")

if args.sites: todo = args.sites
elif args.plot_all: todo = R["site_no"].tolist()
else:
    fl = ug.loc[ug.get("area_qc_flag", pd.Series("", index=ug.index)).astype(str) == "flag_delineation", "site_no"].tolist()
    todo = R.loc[(R["group"] == "resolution_limit") | R["site_no"].isin(fl), "site_no"].tolist()
for i, s in enumerate(todo, 1):
    try: print(f"[{i}/{len(todo)}]", end=" "); zoom(s)
    except Exception as e: print(f"[ERROR] {s}: {e.__class__.__name__}: {e}")
