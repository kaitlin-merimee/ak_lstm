#!/usr/bin/env python
"""
plot_adcp_forward.py -- 2026 field campaign comparison figure.

For each ADCP site, on one axis, in cfs:
    * DOY climatology from the USGS daily record (median line, 10-90 and 25-75 bands)
    * USGS daily mean discharge, 2026 (provisional)
    * forward LSTM run(s): runs/fwd2026_*/test/model_epoch*/test_results.p
    * the ADCP measurement, and the USGS value noted at the time of the measurement

Writes to figures/field2026/:
    adcp_forward_panels.png      2x4 slide panel (8th cell = legend)
    adcp_forward_<site>.png      one figure per site, annotated with the numbers
    adcp_forward_summary.png     1:1 scatter + percent difference from ADCP
    adcp_forward_table.csv       every number on the figures
    unit_conversion_check.csv    mm/d -> cfs factor per site and how it was obtained

Run from the repo root, in the NH env, on a LOGIN node (needs outbound https for NWIS):

    python src/plot_adcp_forward.py            # reads data/field/adcp_usgs_flows.csv

Forward runs are auto-discovered (runs/fwd2026_*); the per-gauge runs/fwd2026_ftloo_<site>
dirs from make_fwd_runs.py are merged into one line. To be explicit:

    python src/plot_adcp_forward.py --adcp data/field/adcp_usgs_flows.csv \
        --run "LSTM zero-shot (lb730)=runs/fwd2026_lb730" \
        --run "LSTM temporal ceiling (best available)=runs/fwd2026_temporal_nse_v3"

UNITS. The pickles hold mm/d. The mm/d -> cfs factor is NOT taken from an area
table by default: it is recovered per site as median(USGS cfs / Caravan mm/d) over
days where both exist (pickle obs first, then the Caravan timeseries CSV). That is
by construction the area the Caravan target was built with, so sim and obs land on
the same footing whichever of nhm_area_km2 / nwis_area_km2 notebook 06 used. The
implied area is written next to both parquet areas in unit_conversion_check.csv.
Fallbacks: gauge_area_qc.parquet (--area-col), then --area SITE=KM2.

NWIS. Legacy waterservices (RDB) is tried first, then the new OGC API
(api.waterdata.usgs.gov; set API_USGS_PAT for a higher rate limit). Results are
cached in data/field/nwis_cache/<site>_dv.csv (columns: date,q_cfs,approval). If a
fetch fails, drop a file of that shape in the cache and re-run. --refresh refetches.
"""
import argparse
import glob
import io
import json
import os
import pickle
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

REPO_DEFAULT = "/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm"
CFS_PER_CMS = 35.3146667
# q[mm/d] * A[km2] * 1e6 m2/km2 * 1e-3 m/mm / 86400 s/d = m3/s
CFS_PER_MMD_PER_KM2 = CFS_PER_CMS / 86.4

RUN_STYLE = [  # (substring in run dir name, label, colour) -- also the draw order, bottom to top
    ("temporal", "LSTM temporal ceiling (best available)", "#E69F00"),
    ("ftloo", "LSTM fine-tuned, gauge held out (1st-gen base)", "#009E73"),
    ("lb730", "LSTM zero-shot (lb730)", "#0072B2"),
]
EXTRA_COLOURS = ["#CC79A7", "#56B4E9", "#D55E00", "#F0E442"]
C_OBS, C_CLIM, C_ADCP = "black", "0.55", "#D7191C"
PCT_CAP = 200.0  # summary bar chart y-limit; taller bars are labelled with their value


# --------------------------------------------------------------------------- IO
def read_adcp(path):
    if path.lower().endswith((".xlsx", ".xls")):
        raw = pd.read_excel(path)  # needs openpyxl; the CSV avoids that
        raw.columns = [str(c).strip() for c in raw.columns]
        df = pd.DataFrame({
            "reach": raw["Reach"].astype(str).str.replace("\xa0", " ").str.strip(),
            "usgs_site_no": raw["USGS Gauge"].astype(int).astype(str).str.zfill(8),
            "meas_date": pd.to_datetime(raw["measDate"].astype(str), format="%m.%d.%Y"),
            "meas_time_akdt": raw["measTime"].astype(str).str[:5],
            "adcp_q_cfs": raw["ADCP Q [cfs]"].astype(float),
            "usgs_q_cfs": raw["USGS Q [cfs]"].astype(float),
            "notes": raw.get("Notes", pd.Series([""] * len(raw))).fillna(""),
        })
    else:
        df = pd.read_csv(path, dtype={"usgs_site_no": str}, keep_default_na=False)
        df["usgs_site_no"] = df["usgs_site_no"].str.zfill(8)
        df["meas_date"] = pd.to_datetime(df["meas_date"])
        for c in ("adcp_q_cfs", "usgs_q_cfs"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.reset_index(drop=True)


def _top_pickle(run_dir):
    pk = glob.glob(os.path.join(run_dir, "test", "model_epoch*", "test_results.p"))
    return max(pk, key=lambda p: int(re.search(r"model_epoch(\d+)", p).group(1))) if pk else None


def discover_runs(repo, run_args):
    """-> list of (label, colour, [pickle paths]). Highest epoch per run dir.
    A label may own several run dirs (one forward run per held-out gauge): pass a glob,
    e.g. --run "LABEL=runs/fwd2026_ftloo_*". Their per-basin results are merged."""
    groups = {}  # key -> [explicit label or None, [run dirs]]
    if run_args:
        for a in run_args:
            label, _, path = a.partition("=")
            if not path:
                label, path = "", a
            path = path.strip()
            pat = path if os.path.isabs(path) else os.path.join(repo, path)
            dirs = sorted(d for d in glob.glob(pat) if os.path.isdir(d))
            if not dirs and os.path.isdir(path):
                dirs = [path]
            if not dirs:
                print(f"  [skip] nothing matches {pat}")
            groups.setdefault(a, [label.strip() or None, []])[1].extend(dirs)
    else:
        for d in sorted(glob.glob(os.path.join(repo, "runs", "fwd2026_*"))):
            name = os.path.basename(d)
            key = next((k for k, _, _ in RUN_STYLE if k in name), name)
            groups.setdefault(key, [None, []])[1].append(d)

    out, extra = [], iter(EXTRA_COLOURS)
    for key, (explicit, dirs) in groups.items():
        pks = []
        for d in dirs:
            pk = _top_pickle(d)
            if pk:
                pks.append(pk)
            else:
                print(f"  [skip] no test_results.p under {d}")
        if not pks:
            continue
        names = " ".join(os.path.basename(d) for d in dirs)
        style = next(((lab, col) for k, lab, col in RUN_STYLE if k in names), None)
        label = explicit or (style[0] if style else os.path.basename(dirs[0]))
        out.append((label, style[1] if style else next(extra, "0.3"), pks))
    order = {col: i for i, (_, _, col) in enumerate(RUN_STYLE)}  # ceiling underneath, zero-shot on top
    out.sort(key=lambda t: order.get(t[1], 1.5))
    return out


def series_from_pickle(results, site):
    """-> (sim, obs) daily Series in mm/d, or (None, None) if the site is absent."""
    keys = [k for k in results if str(k).endswith(site)]
    if not keys:
        return None, None
    entry = results[keys[0]]
    freq = "1D" if "1D" in entry else next(iter(entry))
    ds = entry[freq]["xr"]
    sim_v = [v for v in ds.data_vars if str(v).endswith("_sim")][0]
    obs_v = [v for v in ds.data_vars if str(v).endswith("_obs")]

    def to_series(var):
        da = ds[var]
        if "time_step" in da.dims:
            da = da.isel(time_step=-1)
        s = da.to_series()
        s.index = pd.to_datetime(s.index).normalize()
        return s.astype(float)

    sim = to_series(sim_v).clip(lower=0.0)
    obs = to_series(obs_v[0]) if obs_v else pd.Series(dtype=float)
    return sim, obs


def caravan_obs(pickle_path, site):
    """Caravan target (mm/d) from the timeseries CSV, located via the run's config."""
    run_dir = os.path.dirname(os.path.dirname(os.path.dirname(pickle_path)))
    cfg = os.path.join(run_dir, "config.yml")
    if not os.path.exists(cfg):
        return pd.Series(dtype=float)
    data_dir = None
    with open(cfg) as f:
        for line in f:
            if line.strip().startswith("data_dir:"):
                data_dir = line.split(":", 1)[1].strip().strip("'\"")
    if not data_dir:
        return pd.Series(dtype=float)
    hits = glob.glob(os.path.join(data_dir, "timeseries", "csv", "*", f"*{site}.csv"))
    if not hits:
        return pd.Series(dtype=float)
    df = pd.read_csv(hits[0])
    if "date" not in df.columns or "streamflow" not in df.columns:
        return pd.Series(dtype=float)
    s = pd.Series(df["streamflow"].astype(float).values,
                  index=pd.to_datetime(df["date"]).dt.normalize())
    return s.dropna()


# ------------------------------------------------------------------------- NWIS
def _get(url, headers=None, timeout=90):
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "ak_lstm/plot_adcp_forward"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def fetch_dv_legacy(site, end):
    url = ("https://waterservices.usgs.gov/nwis/dv/?format=rdb"
           f"&sites={site}&parameterCd=00060&statCd=00003&startDT=1900-01-01&endDT={end}")
    txt = _get(url)
    lines = [l for l in txt.splitlines() if l and not l.startswith("#")]
    if len(lines) < 3:
        raise ValueError("empty RDB response")
    df = pd.read_csv(io.StringIO("\n".join([lines[0]] + lines[2:])), sep="\t", dtype=str)
    vcols = [c for c in df.columns if c.endswith("_00060_00003")]
    if not vcols:
        raise ValueError(f"no 00060_00003 column in {list(df.columns)}")
    vals = {c: pd.to_numeric(df[c], errors="coerce") for c in vcols}
    best = max(vcols, key=lambda c: vals[c].notna().sum())  # if >1 time series id
    return pd.DataFrame({"date": pd.to_datetime(df["datetime"]).dt.normalize(),
                         "q_cfs": vals[best].values,
                         "approval": df.get(best + "_cd", pd.Series([""] * len(df))).fillna("").str[:1]})


def fetch_dv_ogc(site, end):
    headers = {"User-Agent": "ak_lstm/plot_adcp_forward", "Accept": "application/geo+json"}
    if os.environ.get("API_USGS_PAT"):
        headers["X-Api-Key"] = os.environ["API_USGS_PAT"]
    q = urllib.parse.urlencode({
        "f": "json", "monitoring_location_id": f"USGS-{site}", "parameter_code": "00060",
        "statistic_id": "00003", "limit": 10000, "skipGeometry": "true",
        "properties": "time,value,approval_status", "datetime": f"../{end}"})
    last = None
    for base in ("https://api.waterdata.usgs.gov/ogcapi/v0", "https://api.waterdata.usgs.gov/ogcapi/v1"):
        url, rows = f"{base}/collections/daily/items?{q}", []
        try:
            for _ in range(40):  # pages
                js = json.loads(_get(url, headers))
                for ft in js.get("features", []):
                    p = ft.get("properties", {})
                    rows.append((p.get("time"), p.get("value"), (p.get("approval_status") or "")[:1]))
                nxt = [l["href"] for l in js.get("links", []) if l.get("rel") == "next"]
                if not nxt:
                    break
                url = nxt[0]
            if rows:
                df = pd.DataFrame(rows, columns=["date", "q_cfs", "approval"])
                df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
                df["q_cfs"] = pd.to_numeric(df["q_cfs"], errors="coerce")
                return df
        except Exception as e:  # try the next base
            last = e
    raise last or ValueError("OGC API returned no rows")


def usgs_daily(site, cache_dir, refresh, end):
    """-> Series of daily mean Q (cfs) indexed by date; empty Series if unavailable."""
    os.makedirs(cache_dir, exist_ok=True)
    cache = os.path.join(cache_dir, f"{site}_dv.csv")
    if os.path.exists(cache) and not refresh:
        df = pd.read_csv(cache, parse_dates=["date"])
        src = "cache"
    else:
        df, src = None, None
        for name, fn in (("waterservices", fetch_dv_legacy), ("ogcapi", fetch_dv_ogc)):
            try:
                df, src = fn(site, end), name
                break
            except Exception as e:
                print(f"  [warn] {site}: {name} fetch failed ({type(e).__name__}: {e})")
        if df is None:
            print(f"  [warn] {site}: NO USGS daily record. Put date,q_cfs,approval rows in {cache}")
            return pd.Series(dtype=float, index=pd.DatetimeIndex([])), "none"
        df = df.dropna(subset=["q_cfs"]).drop_duplicates("date").sort_values("date")
        df.to_csv(cache, index=False)
    s = pd.Series(df["q_cfs"].astype(float).values, index=pd.to_datetime(df["date"]).dt.normalize())
    s = s[s >= 0].sort_index()
    return s, src


# ------------------------------------------------------------------- derived
def doy_climatology(q, before_year, start_year, stat, smooth):
    """Quantiles by calendar day from years [start_year, before_year). Feb 29 dropped."""
    s = q[(q.index.year < before_year) & (q.index.year >= start_year)].dropna()
    s = s[~((s.index.month == 2) & (s.index.day == 29))]
    if s.empty:
        return None, 0
    key = s.index.strftime("%m-%d")
    g = s.groupby(key)
    clim = pd.DataFrame({"p10": g.quantile(0.10), "p25": g.quantile(0.25), "p50": g.quantile(0.50),
                         "p75": g.quantile(0.75), "p90": g.quantile(0.90), "mean": g.mean()})
    clim = clim.reindex(pd.date_range("2001-01-01", "2001-12-31").strftime("%m-%d"))
    if smooth and smooth > 1:  # circular centred rolling mean; day-to-day quantile noise only
        pad = smooth
        ext = pd.concat([clim.iloc[-pad:], clim, clim.iloc[:pad]])
        clim = ext.rolling(smooth, center=True, min_periods=1).mean().iloc[pad:-pad]
    clim["line"] = clim["mean"] if stat == "mean" else clim["p50"]
    return clim, s.index.year.nunique()


def clim_on_dates(clim, dates):
    key = pd.DatetimeIndex(dates).strftime("%m-%d")
    key = np.where(key == "02-29", "02-28", key)
    out = clim.reindex(key)
    out.index = dates
    return out


def conversion_factor(site, usgs, pickle_obs, csv_obs, area_tbl, area_col, overrides):
    """-> dict(factor cfs per mm/d, method, implied_area_km2, n, spread)."""
    if site in overrides:
        a = overrides[site]
        return dict(factor=a * CFS_PER_MMD_PER_KM2, method="--area override", implied_area_km2=a, n=0, spread=np.nan)
    for name, obs in (("pickle obs vs NWIS", pickle_obs), ("Caravan CSV vs NWIS", csv_obs)):
        if obs is None or len(obs) == 0 or len(usgs) == 0:
            continue
        j = pd.concat([usgs.rename("cfs"), obs.rename("mm")], axis=1, join="inner").dropna()
        j = j[(j["mm"] > 0.01) & (j["cfs"] > 0)]
        if len(j) >= 30:
            r = j["cfs"] / j["mm"]
            f = float(r.median())
            spread = float((r.quantile(0.75) - r.quantile(0.25)) / f)
            return dict(factor=f, method=name, implied_area_km2=f / CFS_PER_MMD_PER_KM2, n=len(j), spread=spread)
    if area_tbl is not None and site in area_tbl.index and area_col in area_tbl.columns:
        a = float(area_tbl.loc[site, area_col])
        if np.isfinite(a) and a > 0:
            return dict(factor=a * CFS_PER_MMD_PER_KM2, method=f"gauge_area_qc.{area_col}",
                        implied_area_km2=a, n=0, spread=np.nan)
    return None


def load_area_table(repo):
    p = os.path.join(repo, "data", "spatial", "gauge_area_qc.parquet")
    if not os.path.exists(p):
        return None
    try:
        t = pd.read_parquet(p)
    except Exception as e:
        print(f"  [warn] could not read {p}: {e}")
        return None
    t["usgs_site_no"] = t["usgs_site_no"].astype(str).str.zfill(8)
    return t.dropna(subset=["usgs_site_no"]).drop_duplicates("usgs_site_no").set_index("usgs_site_no")


# ------------------------------------------------------------------- plotting
def _kfmt(x, _):
    return f"{x:,.0f}"


def draw_site(ax, rec, t0, t1, logy, annotate):
    dates = pd.date_range(t0, t1)
    if rec["clim"] is not None:
        c = clim_on_dates(rec["clim"], dates)
        ax.fill_between(dates, c["p10"], c["p90"], color=C_CLIM, alpha=0.20, lw=0, zorder=1)
        ax.fill_between(dates, c["p25"], c["p75"], color=C_CLIM, alpha=0.30, lw=0, zorder=1)
        ax.plot(dates, c["line"], color="0.35", lw=1.2, ls="--", zorder=2)
    for label, colour, sim in rec["sims"]:
        s = sim[(sim.index >= t0) & (sim.index <= t1)]
        ax.plot(s.index, s.values, color=colour, lw=1.8, zorder=4)
    u = rec["usgs"]
    u = u[(u.index >= t0) & (u.index <= t1)]
    if len(u):
        ax.plot(u.index, u.values, color=C_OBS, lw=1.6, zorder=5)
    d = rec["meas_date"]
    if np.isfinite(rec["usgs_q_cfs"]):
        ax.plot([d], [rec["usgs_q_cfs"]], marker="D", ms=6.5, mfc="white", mec="black", mew=1.4, ls="none", zorder=7)
    ax.plot([d], [rec["adcp_q_cfs"]], marker="*", ms=17, mfc=C_ADCP, mec="black", mew=0.9, ls="none", zorder=8)

    ax.set_xlim(t0, t1)
    if logy:
        ax.set_yscale("log")
    else:
        ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(FuncFormatter(_kfmt))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.grid(alpha=0.25, lw=0.6)
    ax.set_title(f"{rec['reach']}\nUSGS {rec['site']}", fontsize=10.5, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    if annotate:
        lines = [f"{d:%d %b %Y}", f"ADCP  {rec['adcp_q_cfs']:,.0f} cfs"]
        if np.isfinite(rec["usgs_q_cfs"]):
            lines.append(f"USGS at meas. time  {rec['usgs_q_cfs']:,.0f}")
        for label, _, sim in rec["sims"]:
            v = sim.get(d, np.nan)
            if np.isfinite(v):
                lines.append(f"{label}  {v:,.0f}")
        ax.text(0.015, 0.97, "\n".join(lines), transform=ax.transAxes, va="top", ha="left", fontsize=9,
                bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9), zorder=10)


def legend_handles(runs, clim_stat, have_clim):
    h = [Line2D([], [], marker="*", ms=15, mfc=C_ADCP, mec="black", ls="none", label="ADCP measurement"),
         Line2D([], [], marker="D", ms=6.5, mfc="white", mec="black", mew=1.4, ls="none",
                label="USGS Q at time of ADCP measurement"),
         Line2D([], [], color=C_OBS, lw=1.6, label="USGS daily mean (2026 provisional)")]
    for label, colour, _ in reversed(runs):
        h.append(Line2D([], [], color=colour, lw=1.8, label=label))
    if have_clim:
        h += [Line2D([], [], color="0.35", lw=1.2, ls="--", label=f"DOY climatology ({clim_stat})"),
              Patch(fc=C_CLIM, alpha=0.45, lw=0, label="DOY 25th-75th percentile"),
              Patch(fc=C_CLIM, alpha=0.20, lw=0, label="DOY 10th-90th percentile")]
    return h


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=REPO_DEFAULT if os.path.isdir(REPO_DEFAULT) else os.getcwd())
    ap.add_argument("--adcp", default=None,
                    help="adcp_usgs_flows.csv (or the .xlsx); default <repo>/data/field/adcp_usgs_flows.csv")
    ap.add_argument("--run", action="append", help='"LABEL=run_dir", repeatable; default runs/fwd2026_*')
    ap.add_argument("--out", default=None, help="default <repo>/figures/field2026")
    ap.add_argument("--start", default="2026-05-01")
    ap.add_argument("--end", default=None, help="default = last simulated day")
    ap.add_argument("--clim-stat", choices=["median", "mean"], default="median")
    ap.add_argument("--clim-start-year", type=int, default=1900)
    ap.add_argument("--clim-smooth", type=int, default=7, help="days; 1 = none")
    ap.add_argument("--area-col", default="nhm_area_km2")
    ap.add_argument("--area", action="append", default=[], help="SITE=KM2 override, repeatable")
    ap.add_argument("--logy", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="refetch NWIS even if cached")
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()
    a.repo = os.path.abspath(a.repo)
    if a.adcp is None:
        cands = [os.path.join(a.repo, "data", "field", f) for f in ("adcp_usgs_flows.csv", "ADCP_usgs_flows.xlsx")]
        cands += ["adcp_usgs_flows.csv", "ADCP_usgs_flows.xlsx"]
        a.adcp = next((c for c in cands if os.path.exists(c)), None)
        if a.adcp is None:
            sys.exit("No ADCP table found. Looked for:\n  " + "\n  ".join(cands) + "\nPass --adcp PATH.")
        print(f"ADCP table: {a.adcp}")

    out = a.out or os.path.join(a.repo, "figures", "field2026")
    os.makedirs(out, exist_ok=True)
    cache_dir = os.path.join(a.repo, "data", "field", "nwis_cache")
    overrides = {s.split("=")[0].zfill(8): float(s.split("=")[1]) for s in a.area}

    adcp = read_adcp(a.adcp)
    print(f"ADCP sites: {len(adcp)}")
    runs = discover_runs(a.repo, a.run)
    if not runs:
        sys.exit("No forward-run pickles found. Pass --run LABEL=run_dir.")
    loaded = []
    for label, colour, pks in runs:
        res = {}
        for pk in pks:
            with open(pk, "rb") as f:
                res.update(pickle.load(f))
        k0 = next(iter(res))
        where = pks[0] if len(pks) == 1 else f"{len(pks)} run dirs merged, e.g. {pks[0]}"
        print(f"  {label}: {where}\n      {len(res)} basins, e.g. {k0}")
        loaded.append((label, colour, pks[0], res))

    area_tbl = load_area_table(a.repo)
    today = pd.Timestamp.today().normalize()
    meas_year = int(adcp["meas_date"].dt.year.max())

    recs, conv_rows, table = [], [], []
    for _, r in adcp.iterrows():
        site = r["usgs_site_no"]
        print(f"\n{site}  {r['reach']}")
        usgs, src = usgs_daily(site, cache_dir, a.refresh, f"{today:%Y-%m-%d}")
        if len(usgs):
            print(f"  USGS daily: {usgs.index.min():%Y-%m-%d} -> {usgs.index.max():%Y-%m-%d}  n={len(usgs)}  [{src}]")

        raw, pk_obs, csv_obs = [], None, None
        for label, colour, pk, res in loaded:
            sim, obs = series_from_pickle(res, site)
            if sim is None:
                print(f"  [warn] not in {label}")
                continue
            raw.append((label, colour, sim))
            if pk_obs is None and obs is not None and obs.notna().sum() >= 30:
                pk_obs = obs.dropna()
            if csv_obs is None:
                csv_obs = caravan_obs(pk, site)

        conv = conversion_factor(site, usgs, pk_obs, csv_obs, area_tbl, a.area_col, overrides)
        row = dict(site=site, reach=r["reach"])
        if conv is None:
            print("  [WARN] no mm/d -> cfs factor; sims NOT drawn. Pass --area SITE=KM2.")
            sims = []
        else:
            sims = [(l, c, s * conv["factor"]) for l, c, s in raw]
            row.update(conv)
            msg = f"  mm/d -> cfs x{conv['factor']:.3f} via {conv['method']} (implied area {conv['implied_area_km2']:,.0f} km2"
            if conv["n"]:
                msg += f", n={conv['n']}, IQR/median {conv['spread']:.3%}"
            print(msg + ")")
            if conv["n"] and conv["spread"] > 0.02:
                print("  [WARN] ratio is not constant -- Caravan obs and NWIS disagree (revised record?). Check before trusting cfs.")
        if area_tbl is not None and site in area_tbl.index:
            for c in ("nhm_area_km2", "nwis_area_km2"):
                if c in area_tbl.columns:
                    row[c] = float(area_tbl.loc[site, c])
            if conv is not None and "nhm_area_km2" in row:
                print(f"      parquet: nhm {row.get('nhm_area_km2', np.nan):,.0f}  nwis {row.get('nwis_area_km2', np.nan):,.0f} km2")
        conv_rows.append(row)

        clim, n_years = (None, 0)
        if len(usgs):
            clim, n_years = doy_climatology(usgs, meas_year, a.clim_start_year, a.clim_stat, a.clim_smooth)
            print(f"  DOY climatology: {n_years} years (< {meas_year})")

        d = r["meas_date"]
        rec = dict(site=site, reach=r["reach"], meas_date=d, adcp_q_cfs=float(r["adcp_q_cfs"]),
                   usgs_q_cfs=float(r["usgs_q_cfs"]) if pd.notna(r["usgs_q_cfs"]) else np.nan,
                   usgs=usgs, sims=sims, clim=clim)
        recs.append(rec)

        t = dict(site=site, reach=r["reach"], meas_date=f"{d:%Y-%m-%d}", meas_time_akdt=r["meas_time_akdt"],
                 adcp_q_cfs=rec["adcp_q_cfs"], usgs_at_meas_time_cfs=rec["usgs_q_cfs"],
                 usgs_daily_mean_cfs=float(usgs.get(d, np.nan)) if len(usgs) else np.nan,
                 clim_years=n_years)
        if clim is not None:
            c = clim_on_dates(clim, [d]).iloc[0]
            t.update(clim_line_cfs=c["line"], clim_p10_cfs=c["p10"], clim_p90_cfs=c["p90"])
        for label, _, sim in sims:
            t[f"{label} [cfs]"] = float(sim.get(d, np.nan))
        table.append(t)

    tab = pd.DataFrame(table)
    val_cols = [c for c in tab.columns if c.endswith("_cfs") or c.endswith("[cfs]")]
    for c in val_cols:
        if c not in ("adcp_q_cfs", "clim_p10_cfs", "clim_p90_cfs"):
            tab[f"pct_vs_adcp | {c}"] = 100.0 * (tab[c] - tab["adcp_q_cfs"]) / tab["adcp_q_cfs"]
    tab.to_csv(os.path.join(out, "adcp_forward_table.csv"), index=False, float_format="%.2f")
    pd.DataFrame(conv_rows).to_csv(os.path.join(out, "unit_conversion_check.csv"), index=False, float_format="%.4f")

    # ---- window
    sim_ends = [s.index.max() for rc in recs for _, _, s in rc["sims"]]
    t0 = pd.Timestamp(a.start)
    t1 = pd.Timestamp(a.end) if a.end else (max(sim_ends) if sim_ends else adcp["meas_date"].max() + pd.Timedelta(days=10))
    run_styles = [(l, c, None) for l, c, _, _ in loaded]
    have_clim = any(rc["clim"] is not None for rc in recs)
    handles = legend_handles(run_styles, a.clim_stat, have_clim)

    # ---- 1. slide panel
    n = len(recs)
    ncol = 4 if n > 3 else n
    nrow = int(np.ceil((n + 1) / ncol))  # +1 cell for the legend
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 3.9 * nrow), squeeze=False)
    flat = axes.ravel()
    for ax, rc in zip(flat, recs):
        draw_site(ax, rc, t0, t1, a.logy, annotate=False)
    for ax in flat[::ncol]:
        ax.set_ylabel("Discharge [cfs]")
    for ax in flat[n:]:
        ax.axis("off")
    flat[n].legend(handles=handles, loc="center", frameon=False, fontsize=10.5, handlelength=2.4, labelspacing=0.9)
    fig.suptitle(f"2026 field campaign: ADCP vs. forward LSTM runs, USGS gauges and DOY climatology "
                 f"({t0:%d %b} - {t1:%d %b %Y})", fontsize=13.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    p = os.path.join(out, "adcp_forward_panels.png")
    fig.savefig(p, dpi=a.dpi)
    plt.close(fig)
    print(f"\nwrote {p}")

    # ---- 2. one per site
    for rc in recs:
        fig, ax = plt.subplots(figsize=(10.5, 5.8))
        draw_site(ax, rc, t0, t1, a.logy, annotate=True)
        ax.set_ylabel("Discharge [cfs]")
        # below the axes: every measurement is in August, i.e. under an upper-right legend
        fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.5, frameon=False)
        fig.tight_layout(rect=(0, 0.11, 1, 1))
        fig.savefig(os.path.join(out, f"adcp_forward_{rc['site']}.png"), dpi=a.dpi)
        plt.close(fig)

    # ---- 3. summary
    series = [("USGS at meas. time", "usgs_at_meas_time_cfs", "white", "D"),
              ("USGS daily mean", "usgs_daily_mean_cfs", "black", "o")]
    series += [(l, f"{l} [cfs]", c, "s") for l, c, _ in reversed(run_styles)]
    if "clim_line_cfs" in tab.columns:
        series.append((f"DOY climatology ({a.clim_stat})", "clim_line_cfs", "0.6", "^"))
    series = [s for s in series if s[1] in tab.columns and tab[s[1]].notna().any()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw=dict(width_ratios=[1, 1.45]))
    lo = 0.6 * np.nanmin(tab[[s[1] for s in series] + ["adcp_q_cfs"]].values)
    hi = 1.6 * np.nanmax(tab[[s[1] for s in series] + ["adcp_q_cfs"]].values)
    ax1.plot([lo, hi], [lo, hi], color="0.3", lw=1)
    ax1.fill_between([lo, hi], [0.8 * lo, 0.8 * hi], [1.2 * lo, 1.2 * hi], color="0.85", lw=0, label="±20%")
    for lab, col, colour, mk in series:
        ax1.scatter(tab["adcp_q_cfs"], tab[col], s=70, marker=mk, c=colour, edgecolors="black", linewidths=0.9,
                    label=lab, zorder=3)
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(lo, hi); ax1.set_ylim(lo, hi)
    ax1.xaxis.set_major_formatter(FuncFormatter(_kfmt)); ax1.yaxis.set_major_formatter(FuncFormatter(_kfmt))
    ax1.set_xlabel("ADCP discharge [cfs]"); ax1.set_ylabel("Estimate on the measurement day [cfs]")
    ax1.grid(alpha=0.25, which="both", lw=0.5); ax1.legend(fontsize=8.5, loc="lower right", framealpha=0.95)
    ax1.set_title("Against the ADCP measurement", loc="left", fontsize=11)

    x = np.arange(len(tab)); w = 0.8 / max(len(series), 1)
    for i, (lab, col, colour, _) in enumerate(series):
        pct = 100.0 * (tab[col] - tab["adcp_q_cfs"]) / tab["adcp_q_cfs"]
        xpos = x + (i - (len(series) - 1) / 2) * w
        ax2.bar(xpos, pct, w, color=colour, edgecolor="black", lw=0.7, label=lab)
        for xx, pp in zip(xpos, pct):  # bars that run off the capped axis get their value written in
            if np.isfinite(pp) and pp > PCT_CAP:
                ax2.text(xx, PCT_CAP * 0.98, f"+{pp:,.0f}%", rotation=90, ha="center", va="top", fontsize=7.5,
                         color="white" if colour in ("black", "#0072B2") else "black")
    ax2.axhline(0, color="black", lw=1)
    ax2.set_ylim(-100, PCT_CAP)
    ax2.axhspan(-20, 20, color="0.85", lw=0, zorder=0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{re.sub(r' AK$', '', rr)}\n{dd[5:]}" for rr, dd in zip(tab["reach"], tab["meas_date"])],
                        fontsize=8.5, rotation=20, ha="right")
    ax2.set_ylabel("Difference from ADCP [%]")
    ax2.grid(axis="y", alpha=0.25, lw=0.6)
    ax2.set_title("Percent difference from ADCP (grey band = ±20%)", loc="left", fontsize=11)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False); ax2.spines[sp].set_visible(False)
    fig.tight_layout()
    p = os.path.join(out, "adcp_forward_summary.png")
    fig.savefig(p, dpi=a.dpi)
    plt.close(fig)
    print(f"wrote {p}\nwrote {os.path.join(out, 'adcp_forward_table.csv')}\nwrote {os.path.join(out, 'unit_conversion_check.csv')}")

    show = ["site", "adcp_q_cfs"] + [s[1] for s in series]
    with pd.option_context("display.width", 200, "display.float_format", "{:,.0f}".format):
        print("\n" + tab[show].to_string(index=False))


if __name__ == "__main__":
    main()
