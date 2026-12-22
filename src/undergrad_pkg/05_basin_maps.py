"""Step 5 (for curiosity) - map a few basins showing: the gauge, the fabric POI, the FINE MERIT reference units
(Reference_19.gpkg), the aggregated NHM catchments/segments, the polygon we chose, on a basemap with scale bar + north arrow.

    python 05_basin_maps.py                         # auto-picks 5 basins that tell the story
    python 05_basin_maps.py --sites 15106970 15290000
    python 05_basin_maps.py --basemap topo          # imagery (default) | topo | osm | none
    python 05_basin_maps.py --all                   # EVERY USGS gauge that has a basin polygon -> figs/<group>/ + figs/all_basins.pdf
Needs: steps 1 + 3 + 4 already run (ak_handoff_package.gpkg, usgs_gauges.csv, poi_placement_check.csv),
       and `pip install contextily` for the basemap (the login node needs internet; falls back to a plain background).
Output: OUT/figs/basin_<site>.png
"""
import argparse, collections
import numpy as np, pandas as pd, geopandas as gpd, pyogrio
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from shapely.geometry import box, Point
from akh_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--sites", nargs="*"); ap.add_argument("--n", type=int, default=5)
ap.add_argument("--all", action="store_true"); ap.add_argument("--dpi", type=int, default=170)
ap.add_argument("--no-pdf", action="store_true", help="with --all, skip the combined PDF")
ap.add_argument("--basemap", default="imagery", choices=["imagery", "topo", "osm", "none"])
ap.add_argument("--pad", type=float, default=0.15, help="extent padding as a fraction")
args = ap.parse_args()
paths = P(); CRS = "EPSG:3338"
pkg = OUT / "ak_handoff_package.gpkg"
FIG = OUT / "figs"; FIG.mkdir(exist_ok=True)

basins = gpd.read_file(pkg, layer="basins").to_crs(CRS)
gauges = gpd.read_file(pkg, layer="usgs_gauges").to_crs(CRS)
pois = gpd.read_file(pkg, layer="hydrofabric_pois").to_crs(CRS)
segs = gpd.read_file(pkg, layer="hydrofabric_segments").to_crs(CRS)
cats = gpd.read_file(pkg, layer="hydrofabric_catchments").to_crs(CRS)
chk = pd.read_csv(OUT / "poi_placement_check.csv", dtype={"site_no": str})
try: refb = gpd.read_file(pkg, layer="usgs_reference_basins").to_crs(CRS)
except Exception: refb = None; print("[info] no usgs_reference_basins layer in the package (run step 7) - maps will omit the USGS polygon")
cmpf = OUT / "basin_vs_usgs_reference.csv"
cmp_ = pd.read_csv(cmpf, dtype={"site_no": str}).set_index("site_no") if cmpf.exists() else None
ug = pd.read_csv(OUT / "usgs_gauges.csv", dtype={"site_no": str})
refpath = paths["fabric"].parent / "reference_19.gpkg" if paths["fabric"] else None
if refpath is None or not refpath.exists():
    alt = [p for p in (paths["fabric"].parent.glob("[Rr]eference_19.gpkg") if paths["fabric"] else [])]
    refpath = alt[0] if alt else None
if refpath is None:
    print("[WARN] Reference_19.gpkg not found: the fine MERIT layers will be skipped")
else:
    lays = [l for l, _ in pyogrio.list_layers(refpath)]
    ref_cat_l = next((l for l in lays if "catchment" in l.lower()), None)
    ref_fl_l = next((l for l in lays if "flowline" in l.lower()), None)
    print(f"[info] reference layers: catchments='{ref_cat_l}', flowlines='{ref_fl_l}'")

# ---------- choose the basins ----------
def choose(n):
    d = chk.merge(ug[["site_no"] + [c for c in ("pct_diff", "area_qc_flag", "nwis_name") if c in ug.columns]], on="site_no", how="left")
    d = d[d["has_gage_poi"] & d["site_no"].isin(basins["site_id"])]
    d["ratio"] = d["own_catchment_km2"] / d["usgs_area_km2"]
    picks, why = [], {}
    def add(row, reason):
        if row is not None and row["site_no"] not in picks:
            picks.append(row["site_no"]); why[row["site_no"]] = reason
    rl = d[d["group"] == "resolution_limit"]
    if len(rl):
        add(rl.loc[rl["ratio"].idxmax()], "resolution limit: most oversized unit")
        add(rl.loc[rl["dist_gauge_to_poi_m"].idxmax()], "resolution limit: POI furthest from gauge")
        add(rl.loc[rl["ratio"].idxmin()], "resolution limit: mildest case")
    ev = d[d["group"] == "evaluated"]
    if "area_qc_flag" in ev and "pct_diff" in ev:
        fl = ev[ev["area_qc_flag"].astype(str) == "flag_delineation"]
        if len(fl): add(fl.loc[fl["pct_diff"].idxmax()], "evaluated, flagged but retained")
        ok = ev[ev["area_qc_flag"].astype(str) != "flag_delineation"]
        if len(ok): add(ok.loc[ok["pct_diff"].abs().idxmin()], "evaluated, area matches well (contrast)")
    return picks[:n], why
def choose_all():
    d = chk.merge(ug[["site_no"] + [c for c in ("area_qc_flag", "pct_diff") if c in ug.columns]], on="site_no", how="left")
    d = d[d["site_no"].isin(basins.loc[basins["site_type"] == "usgs_gauge", "site_id"])].copy()
    flagged = d.get("area_qc_flag", pd.Series("", index=d.index)).astype(str) == "flag_delineation"
    d["grp"] = np.select([d["group"] == "resolution_limit", (d["group"] == "evaluated") & flagged, d["group"] == "evaluated",
                          d["group"] == "excluded_from_eval"],
                         ["1_resolution_limit_excluded", "2_evaluated_flagged_retained", "4_evaluated_area_ok", "3_excluded_other"],
                         default="5_not_in_eval_table")
    d["ratio"] = d["own_catchment_km2"] / d["usgs_area_km2"]
    d = d.sort_values(["grp", "ratio"], ascending=[True, False])
    return d["site_no"].tolist(), dict(zip(d["site_no"], d["grp"]))
if args.all:
    sites, why = choose_all()
elif args.sites:
    sites, why = args.sites, {s: "user-selected" for s in args.sites}
else:
    sites, why = choose(args.n)
print("[info] mapping:", {s: why[s] for s in sites})

# ---------- helpers ----------
def upstream_set(seg, rev):
    seen, st = set(), [seg]
    while st:
        s = st.pop()
        if s in seen: continue
        seen.add(s); st.extend(rev.get(s, []))
    return seen
rev = collections.defaultdict(list)
for s, t in zip(segs["seg_id"].astype("int64"), pd.to_numeric(segs["to_segment"], errors="coerce").fillna(0).astype("int64")):
    rev[t].append(s)

def north_vec(cx, cy):
    """Direction of true north on the EPSG:3338 map at the map centre (grid convergence is large in Alaska)."""
    t = gpd.GeoSeries([Point(cx, cy)], crs=CRS).to_crs(4326).iloc[0]
    a = gpd.GeoSeries([Point(t.x, t.y), Point(t.x, t.y + 0.01)], crs=4326).to_crs(CRS)
    v = np.array([a.iloc[1].x - a.iloc[0].x, a.iloc[1].y - a.iloc[0].y]); return v / np.linalg.norm(v)

def read_ref(layer, ext):
    if not (refpath and layer): return None
    info = pyogrio.read_info(refpath, layer=layer)
    bb = gpd.GeoSeries([box(*ext)], crs=CRS).to_crs(info["crs"]).total_bounds
    g = gpd.read_file(refpath, layer=layer, bbox=tuple(bb))
    return g.to_crs(CRS) if len(g) else None

def basemap(ax):
    if args.basemap == "none": return False
    try:
        import contextily as cx
        src = {"imagery": cx.providers.Esri.WorldImagery, "topo": cx.providers.Esri.WorldTopoMap, "osm": cx.providers.OpenStreetMap.Mapnik}[args.basemap]
        xl, yl = ax.get_xlim(), ax.get_ylim()
        cx.add_basemap(ax, crs=CRS, source=src, attribution_size=6, zorder=0)
        ax.set_xlim(xl); ax.set_ylim(yl); return True
    except Exception as e:
        print(f"[warn] basemap failed ({e.__class__.__name__}: {str(e)[:90]}) - using plain background"); return False

def nice_len(w):
    for L in (200, 100, 50, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1):
        if L * 1000 <= 0.28 * w: return L * 1000
    return 50.0

def panel_frame(ax, ext):
    ax.set_xlim(ext[0], ext[2]); ax.set_ylim(ext[1], ext[3]); ax.set_aspect("equal"); ax.set_facecolor("#d9d9d9")

def decorate(ax, ext, half, north=True, scale=True):
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    W = 2 * half
    if scale:   # true metres: equal-area Alaska projection
        L = nice_len(W); x0, y0 = ext[0] + 0.04 * W, ext[1] + 0.05 * W; h = 0.012 * W
        ax.add_patch(Rectangle((x0 - 0.01 * W, y0 - 0.02 * W), L + 0.05 * W, 0.075 * W, fc="white", ec="none", alpha=0.75, zorder=11))
        ax.add_patch(Rectangle((x0, y0 + 0.012 * W), L / 2, h, fc="black", ec="black", zorder=12))
        ax.add_patch(Rectangle((x0 + L / 2, y0 + 0.012 * W), L / 2, h, fc="white", ec="black", zorder=12))
        ax.text(x0 + L / 2, y0 + 0.032 * W, f"{L/1000:g} km" if L >= 1000 else f"{L:g} m", ha="center", va="bottom", fontsize=9, zorder=13)
    if north:   # tilted to TRUE north at map centre (grid convergence is large in Alaska)
        u = north_vec((ext[0] + ext[2]) / 2, (ext[1] + ext[3]) / 2); tail = np.array([0.92, 0.84]); head = tail + 0.10 * np.array(u)
        ax.annotate("", xy=head, xytext=tail, xycoords="axes fraction", textcoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=2, mutation_scale=18), zorder=13)
        ax.text(*(head + 0.035 * np.array(u)), "N", transform=ax.transAxes, ha="center", va="center", fontsize=13, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8), zorder=13)

def draw(site):
    b = basins[(basins["site_id"] == site) & (basins["site_type"] == "usgs_gauge")].iloc[0]
    g = gauges[gauges["site_no"] == site].iloc[0]
    c = chk[chk["site_no"] == site].iloc[0]
    ph = pois[pois["type_gages"].astype(str).str.contains(site, regex=False)]
    p = ph.iloc[0] if len(ph) else None
    out = int(b["outlet_seg_id"]); up = upstream_set(out, rev)
    cb, sb = cats[cats["seg_id"].isin(up)], segs[segs["seg_id"].isin(up)]
    refg = None
    if refb is not None:
        rr = refb[refb["site_no"] == site]
        if len(rr): refg = rr.loc[[rr.geometry.intersection(b.geometry).area.idxmax()]].geometry.iloc[0]
    geo = b.geometry.union(g.geometry.buffer(50))
    if p is not None: geo = geo.union(p.geometry.buffer(50))
    if refg is not None: geo = geo.union(refg)
    xmin, ymin, xmax, ymax = geo.bounds
    cx_, cy_ = (xmin + xmax) / 2, (ymin + ymax) / 2
    half = max(xmax - xmin, ymax - ymin) / 2 * (1 + args.pad * 2)
    ext = (cx_ - half, cy_ - half, cx_ + half, cy_ + half)
    # zoom panel: gauge + POI
    dgp = g.geometry.distance(p.geometry) if p is not None else 0.0
    zc = ((g.geometry.x + p.geometry.x) / 2, (g.geometry.y + p.geometry.y) / 2) if p is not None else (g.geometry.x, g.geometry.y)
    hz = max(dgp * 0.5 * 1.9, 250.0); extz = (zc[0] - hz, zc[1] - hz, zc[0] + hz, zc[1] + hz)
    fig = plt.figure(figsize=(19.5, 8.8))
    axL = fig.add_axes([0.004, 0.23, 0.327, 0.70]); axR = fig.add_axes([0.337, 0.23, 0.327, 0.70]); axZ = fig.add_axes([0.670, 0.23, 0.327, 0.70])
    for ax_, e_ in ((axL, ext), (axR, ext), (axZ, extz)): panel_frame(ax_, e_)
    got = basemap(axL); basemap(axR); basemap(axZ)
    light = "white" if got and args.basemap == "imagery" else "#555555"
    def ref_line(ax, lw=3.2, z=8):
        if refg is None: return
        gpd.GeoSeries([refg], crs=CRS).boundary.plot(ax=ax, color="black", linewidth=lw + 2.2, zorder=z)
        gpd.GeoSeries([refg], crs=CRS).boundary.plot(ax=ax, color="white", linewidth=lw, zorder=z + 0.1)
    rc, rf = read_ref(ref_cat_l if refpath else None, ext), read_ref(ref_fl_l if refpath else None, ext)
    merit_area = np.nan
    # ---- A: MERIT ----
    if rc is not None:
        rc.boundary.plot(ax=axL, color=light, linewidth=0.8, alpha=0.9, zorder=2)
        hit = rc[rc.contains(g.geometry)]
        if len(hit) == 0: hit = rc.iloc[[int(rc.distance(g.geometry).values.argmin())]]
        hit.plot(ax=axL, color="#00e5ff", alpha=0.35, zorder=2.5); hit.boundary.plot(ax=axL, color="#00bcd4", linewidth=2, zorder=3)
        ac = pick(rc, ["areasqkm", "area_sqkm", "areasqkm_"], "merit area", required=False)
        merit_area = float(hit[ac].iloc[0]) if ac else float(hit.geometry.area.iloc[0] / 1e6)
    if rf is not None: rf.plot(ax=axL, color="#7fdfff", linewidth=1.0, zorder=3)
    ref_line(axL)
    gpd.GeoSeries([b.geometry], crs=CRS).boundary.plot(ax=axL, color="#ff2bd6", linewidth=2.2, linestyle=(0, (4, 2)), zorder=9)
    axL.scatter(g.geometry.x, g.geometry.y, marker="*", s=420, c="#ff1744", edgecolor="black", linewidth=1.2, zorder=10)
    axL.set_title("A. MERIT-Hydro reference units (fabric input)", fontsize=10.5, loc="left")
    # ---- B: NHM + our polygon + USGS polygon ----
    gpd.GeoSeries([b.geometry], crs=CRS).plot(ax=axR, color="#ff2bd6", alpha=0.10, zorder=1.5)
    oc = cb[cb["seg_id"] == out]
    if len(oc): oc.plot(ax=axR, color="#ff9f1c", alpha=0.45, zorder=2.5)
    gpd.GeoSeries([b.geometry], crs=CRS).boundary.plot(ax=axR, color="#ff2bd6", linewidth=4.5, zorder=4)
    cb.boundary.plot(ax=axR, color="#ffe066", linewidth=1.1, zorder=5)
    sb.plot(ax=axR, color="#1f4fff", linewidth=2.4, zorder=6)
    ref_line(axR)
    if p is not None:
        axR.plot([g.geometry.x, p.geometry.x], [g.geometry.y, p.geometry.y], color="black", linewidth=1.2, linestyle=(0, (3, 2)), zorder=9)
        axR.scatter(p.geometry.x, p.geometry.y, marker="^", s=150, c="#00e676", edgecolor="black", linewidth=1.2, zorder=11)
    axR.scatter(g.geometry.x, g.geometry.y, marker="*", s=420, c="#ff1744", edgecolor="black", linewidth=1.2, zorder=12)
    axR.add_patch(Rectangle((extz[0], extz[1]), extz[2] - extz[0], extz[3] - extz[1], fill=False, ec="black", lw=1.6, zorder=13))
    axR.set_title("B. NHM fabric, our polygon (magenta) vs USGS basin (white)", fontsize=10.5, loc="left")
    # ---- C: zoom on gauge vs POI ----
    zb = box(*extz)
    rcz, rfz = read_ref(ref_cat_l if refpath else None, extz), read_ref(ref_fl_l if refpath else None, extz)
    if rcz is not None: rcz.boundary.plot(ax=axZ, color=light, linewidth=0.9, alpha=0.9, zorder=2)
    if rfz is not None: rfz.plot(ax=axZ, color="#7fdfff", linewidth=2.0, zorder=3)
    cz = cats[cats.intersects(zb)]
    if len(cz): cz.boundary.plot(ax=axZ, color="#ffe066", linewidth=1.5, zorder=4)
    sz = segs[segs.intersects(zb)].copy()
    if len(sz):
        isp = sz["seg_id"] == out
        if (~isp).any(): sz[~isp].plot(ax=axZ, color="#ff9f1c", linewidth=3, zorder=5)
        if isp.any(): sz[isp].plot(ax=axZ, color="#1f4fff", linewidth=4, zorder=6)
        ucol = "upstream_area_km2" if "upstream_area_km2" in sz.columns else None
        sz["d"] = sz.distance(g.geometry)
        for _, s_ in sz.sort_values("d").head(5).iterrows():
            lp = s_.geometry.interpolate(s_.geometry.project(g.geometry))
            if not zb.contains(lp): continue
            lab = f"seg {int(s_['seg_id'])}" + (f"\n{s_[ucol]:.1f} km²" if ucol and pd.notna(s_[ucol]) else "")
            axZ.annotate(lab, (lp.x, lp.y), xytext=(7, 7), textcoords="offset points", fontsize=7.5, zorder=14,
                         bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ref_line(axZ)
    gpd.GeoSeries([b.geometry], crs=CRS).boundary.plot(ax=axZ, color="#ff2bd6", linewidth=2.4, zorder=9)
    if p is not None:
        axZ.plot([g.geometry.x, p.geometry.x], [g.geometry.y, p.geometry.y], color="black", linewidth=1.3, linestyle=(0, (3, 2)), zorder=10)
        axZ.scatter(p.geometry.x, p.geometry.y, marker="^", s=190, c="#00e676", edgecolor="black", linewidth=1.3, zorder=11)
    axZ.scatter(g.geometry.x, g.geometry.y, marker="*", s=480, c="#ff1744", edgecolor="black", linewidth=1.3, zorder=12)
    axZ.set_title(f"C. Zoom: gauge vs fabric POI ({dgp:.0f} m apart)" if p is not None else "C. Zoom at gauge (no gauge POI)", fontsize=10.5, loc="left")
    decorate(axL, ext, half, north=False, scale=True); decorate(axR, ext, half, north=True, scale=False); decorate(axZ, extz, hz, north=False, scale=True)
    for ax_ in (axL, axR, axZ): ax_.set_xlim(*( (ext[0], ext[2]) if ax_ is not axZ else (extz[0], extz[2]))); ax_.set_ylim(*( (ext[1], ext[3]) if ax_ is not axZ else (extz[1], extz[3])))
    # ---- info + legends ----
    nm = ug.loc[ug["site_no"] == site, "nwis_name"].iloc[0] if "nwis_name" in ug.columns and (ug["site_no"] == site).any() else ""
    pct = b.get("pct_diff_vs_usgs_area", np.nan)
    def f(v, fmt="{:.1f}"):
        return "n/a" if v is None or pd.isna(v) else fmt.format(v)
    row = ug[ug["site_no"] == site]
    reg = f"{row['regime'].iloc[0]} / {row['subregime'].iloc[0]}" if len(row) and "regime" in row and pd.notna(row["regime"].iloc[0]) else "n/a"
    excl = str(b.get("exclusion_reason", "")) if pd.notna(b.get("exclusion_reason", np.nan)) else ""
    if cmp_ is not None and site in cmp_.index:
        k = cmp_.loc[site]
        refline = (f"USGS published basin {f(k['ref_area_km2'])} km² | IoU with ours {f(k['iou'], '{:.2f}')} | "
                   f"ours outside it {f(k['excess_pct_of_ours'], '{:.0f}')}% | USGS basin we miss {f(k['missing_pct_of_ref'], '{:.0f}')}%")
    else:
        refline = "USGS published basin: none for this gauge"
    info = (f"USGS {site}  {str(nm)[:46]}   [{why.get(site, '')}]\n"
            f"NWIS area {f(c['usgs_area_km2'])} km² | our polygon {f(b['area_km2_poly'])} km² ({f(pct, '{:+.0f}')}%)\n"
            f"{refline}\n"
            f"finest MERIT unit at gauge {f(merit_area)} km² | NHM catchment at gauge {f(c['own_catchment_km2'])} km²\n"
            f"gauge to POI {f(c['dist_gauge_to_poi_m']/1000 if pd.notna(c['dist_gauge_to_poi_m']) else np.nan, '{:.2f}')} km straight line | "
            f"outlet segment {f(c['seg_length_km'])} km long\nregime {reg} | status {b.get('model_role', '')}" + (f" | {excl}" if excl else ""))
    fig.text(0.008, 0.185, info, va="top", ha="left", fontsize=8.6, family="monospace")
    hA = [Patch(fc="#00e5ff", ec="#00bcd4", alpha=0.5, label="MERIT unit containing gauge"),
          Patch(fc="none", ec=light, lw=1, label="MERIT reference catchments"),
          Line2D([], [], color="#7fdfff", lw=1.5, label="MERIT reference flowlines"),
          Line2D([], [], marker="*", color="w", mfc="#ff1744", mec="k", ms=13, label="USGS gauge (true location)")]
    hB = [Line2D([], [], color="white", lw=3.2, path_effects=[pe.Stroke(linewidth=5.5, foreground="black"), pe.Normal()], label="USGS published basin boundary"),
          Patch(fc="none", ec="#ff2bd6", lw=4, label="our polygon (NHM catchments dissolved)"),
          Patch(fc="none", ec="#ffe066", lw=1.5, label="NHM aggregated catchments"),
          Patch(fc="#ff9f1c", ec="none", alpha=0.6, label="NHM catchment serving the gauge"),
          Line2D([], [], color="#1f4fff", lw=2.4, label="NHM segments"),
          Line2D([], [], marker="^", color="w", mfc="#00e676", mec="k", ms=10, label="fabric POI (outlet)")]
    hC = [Line2D([], [], color="#ff9f1c", lw=3, label="other nearby NHM segments (label: id, upstream km²)"),
          Line2D([], [], color="black", lw=1.3, ls=(0, (3, 2)), label="gauge-to-POI line")]
    fig.legend(handles=hA, loc="lower left", bbox_to_anchor=(0.40, 0.005), fontsize=8, frameon=False)
    fig.legend(handles=hB, loc="lower left", bbox_to_anchor=(0.57, 0.005), fontsize=8, frameon=False)
    fig.legend(handles=hC, loc="lower left", bbox_to_anchor=(0.79, 0.005), fontsize=8, frameon=False)
    sub = FIG / str(why.get(site, "")) if args.all else FIG
    sub.mkdir(parents=True, exist_ok=True)
    fpath = sub / f"basin_{site}.png"; fig.savefig(fpath, dpi=args.dpi)
    if pdf is not None: pdf.savefig(fig, dpi=110)
    plt.close(fig); print(f"[ok] {fpath}")

pdf = None
if args.all and not args.no_pdf:
    from matplotlib.backends.backend_pdf import PdfPages
    pdf = PdfPages(FIG / "all_basins.pdf")
done, bad = 0, []
for i, s_ in enumerate(sites, 1):
    try:
        print(f"[{i}/{len(sites)}]", end=" "); draw(s_); done += 1
    except Exception as e:
        bad.append(s_); print(f"[ERROR] {s_}: {e.__class__.__name__}: {e}")
if pdf is not None: pdf.close(); print(f"[ok] {FIG/'all_basins.pdf'}")
print(f"[done] {done} maps written to {FIG}; failed: {bad if bad else 'none'}")
