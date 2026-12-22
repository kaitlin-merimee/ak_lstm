"""Shared helpers for the update figures (fig_regime_hydrographs.py, fig_levers.py, fig_lookback.py).

Everything is read from the scored outputs already in the repo:
  results/eval_gate_v4/*/per_gauge.csv, results/eval_donor_v4/all_vs_S0/per_gauge.csv  (skips *_pre_nov02)
  results/common_gate_v4/*.parquet  (one predictions file per run + observations.parquet)
  data/protocol/managed_flags_v4.csv  (action == exclude)
Run from the repo root. Rerun after any new scoring job; figures are overwritten in place.
"""
import glob
import os
import re
import sys
from datetime import date

import numpy as np
import pandas as pd

PER_GAUGE_GLOBS = ["results/eval_gate_v4/*/per_gauge.csv", "results/eval_donor_v4/all_vs_S0/per_gauge.csv"]
MANAGED = "data/protocol/managed_flags_v4.csv"
COMMON_DIR = "results/common_gate_v4"
OUT_DIR = "results/figures/update"

# categorical order (fixed, never cycled), ink, benchmark gray, surface
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8983", "#e4e3df", "#fcfcfb"


def log(*a):
    print(*a, flush=True)


def gid(s):
    """Gauge key = the USGS station number, so 'akmaritime_15052500' and 15052500 match."""
    m = re.search(r"(\d{8,})", str(s))
    return m.group(1) if m else str(s)


def _truthy(col):
    if col.dtype == bool:
        return col
    return col.astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes"])


def managed_gauges(path=MANAGED):
    if not os.path.exists(path):
        log(f"WARNING: {path} not found -> no managed gauges removed")
        return set()
    m = pd.read_csv(path, dtype=str)
    if "action" not in m.columns:
        sys.exit(f"{path}: no 'action' column (have {list(m.columns)})")
    idcol = next((c for c in m.columns if re.search(r"gauge|basin|site", c, re.I)), m.columns[0])
    out = set(m.loc[m["action"].str.strip().str.lower() == "exclude", idcol].map(gid))
    log(f"managed (action=exclude): {len(out)} gauges from {path} [{idcol}]")
    if not out:
        sys.exit("managed list is empty - refusing to continue (check the file)")
    return out


def load_per_gauge(season="ow", keep_managed=False, globs=PER_GAUGE_GLOBS):
    """Long table run x gauge for one season: scored gauges, managed removed, one row per (run, gauge)."""
    files = sorted(f for g in globs for f in glob.glob(g) if "_pre_nov02" not in f)
    if not files:
        sys.exit(f"no per_gauge.csv found under {globs} (run from the repo root)")
    parts = []
    for f in files:
        d = pd.read_csv(f, dtype={"gauge_id": str})
        d["src"] = os.path.basename(os.path.dirname(f))
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    need = {"run", "gauge_id", "season", "nse"}
    if not need <= set(df.columns):
        sys.exit(f"per_gauge.csv is missing columns {need - set(df.columns)}")
    df["g"] = df["gauge_id"].map(gid)
    df = df[df["season"].astype(str).str.lower() == season]
    if "scored" in df.columns:
        df = df[_truthy(df["scored"])]
    df = df[np.isfinite(df["nse"])]
    if not keep_managed:
        df = df[~df["g"].isin(managed_gauges())]
    df = df.drop_duplicates(["run", "g"], keep="first")
    log(f"per_gauge: {len(files)} files, {df['run'].nunique()} runs, {df['g'].nunique()} gauges, season={season}")
    return df


def match_one(regex, names, what="run"):
    """Return the single name matching regex, or None (with a loud note) on zero / several matches."""
    hits = sorted(n for n in names if re.search(regex, n))
    if len(hits) == 1:
        return hits[0]
    if not hits:
        log(f"  SKIP  {what} /{regex}/: no match")
    else:
        log(f"  SKIP  {what} /{regex}/: {len(hits)} matches, anchor the regex: {hits[:6]}")
    return None


def boot_median(x, n=2000, seed=42):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = np.median(rng.choice(x, size=(n, len(x)), replace=True), axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def pretty(name):
    """Short label for a base run name."""
    s = re.sub(r"_\d{4}_\d{6}$", "", name)
    s = re.sub(r"^bench_c3_(h\d+).*", r"\1", s)
    s = re.sub(r"^abl_c3_", "", s)
    s = re.sub(r"^lookback_c3_", "", s)
    s = re.sub(r"^bench_c3_", "", s)
    return s


def style(plt):
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
    })


def stamp(fig, text):
    fig.text(0.995, 0.005, f"{text}  |  generated {date.today().isoformat()}", ha="right", va="bottom",
             fontsize=7, color=MUTED)


def save(fig, out_dir, stem):
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, stem + ".png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    log(f"wrote {p}")
    return p
