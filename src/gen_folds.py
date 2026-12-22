#!/usr/bin/env python
"""
gen_folds.py -- build LOO and spatial k-fold basin lists for Act 3 fine-tuning.

Writes, under configs/folds/<scheme>/:
    train_<fold>.txt   basins the fine-tune sees
    val_<fold>.txt     same basins as train (NH splits by PERIOD, not basin)
    test_<fold>.txt    held-out basin(s)
and configs/finetune_manifest.csv crossing folds x base models.

Fold membership does NOT depend on the base model, so the basin lists are
written once and the manifest crosses them with each base run dir.

Examples
--------
    python src/gen_folds.py --scheme loo
    python src/gen_folds.py --scheme spatial --k 5
    python src/gen_folds.py --scheme both --k 5 --drop akmaritime_15019990
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm")

# basins with zero valid observations in the 2010-10-01..2015-09-30 window:
# they cannot be scored as a held-out fold and give no gradient as donors.
DEFAULT_DROP = ["akmaritime_15011880", "akmaritime_15015595"]

# base models to fine-tune: short key -> run dir name
BASES = {
    "nse_v3":        "bench_cudalstm_h1024_wd1e5_nse_v3_1707_172539",
    "R_melt":        "strat_R_melt_2507_002315",
    "statics_embed": "abl_statics_embed_2507_002316",
    # low anchor -- spatial folds only, see --anchor
    "ealstm":        "bench_ealstm_h1024_wd1e5_0507_202802",
}
ANCHOR_KEY = "ealstm"

COORD_CANDIDATES = [
    ("data/spatial/gauge_inventory_combined.gpkg", None),
    ("data/spatial/gauge_area_qc.parquet", None),
    ("data/qc/akmaritime_regime_labels.csv", None),
]


# ---------------------------------------------------------------- helpers
def normalise_id(x):
    """15008000 / akmaritime_15008000 / 15008000.0 -> akmaritime_15008000"""
    s = str(x).strip().split("_")[-1]
    s = "".join(ch for ch in s if ch.isdigit())
    return f"akmaritime_{s.zfill(8)}" if s else ""


def load_basins(metrics_csv, min_obs, drop):
    """Eval basin set, taken from the per-basin metrics table the notebook cached."""
    m = pd.read_csv(metrics_csv)
    per = m.groupby("basin")["n_obs"].max()
    keep = sorted(b for b in per.index if per[b] >= min_obs and b not in drop)
    dropped = sorted(set(per.index) - set(keep))
    print(f"basins: {len(per)} total -> {len(keep)} usable")
    if dropped:
        print("  dropped:")
        for b in dropped:
            why = "n_obs=%d" % per[b] if per[b] < min_obs else "explicit --drop"
            print(f"    {b}  ({why})")
    return keep


def load_coords(repo, basins, explicit=None):
    """-> DataFrame indexed by basin with lat/lon. Raises with guidance if not found."""
    tried = []
    cands = [(explicit, None)] if explicit else COORD_CANDIDATES
    for rel, _ in cands:
        if rel is None:
            continue
        p = Path(rel)
        if not p.is_absolute():
            p = repo / rel
        tried.append(str(p))
        if not p.exists():
            continue
        try:
            if p.suffix == ".gpkg":
                import geopandas as gpd
                g = gpd.read_file(p)
                g = g.to_crs(4326)
                pt = g.geometry.representative_point()
                df = pd.DataFrame({"lat": pt.y.values, "lon": pt.x.values})
                idcol = _find_idcol(g)
                df["basin"] = [normalise_id(v) for v in g[idcol]]
            elif p.suffix == ".parquet":
                g = pd.read_parquet(p)
                lat, lon = _find_latlon(g)
                if lat is None:
                    continue
                idcol = _find_idcol(g)
                df = pd.DataFrame({"basin": [normalise_id(v) for v in g[idcol]],
                                   "lat": g[lat].values, "lon": g[lon].values})
            else:
                g = pd.read_csv(p)
                lat, lon = _find_latlon(g)
                if lat is None:
                    continue
                idcol = _find_idcol(g)
                df = pd.DataFrame({"basin": [normalise_id(v) for v in g[idcol]],
                                   "lat": g[lat].values, "lon": g[lon].values})
        except Exception as e:                                    # noqa: BLE001
            print(f"  ({p.name}: {type(e).__name__}: {e})")
            continue

        df = df.dropna(subset=["lat", "lon"]).drop_duplicates("basin").set_index("basin")
        hit = [b for b in basins if b in df.index]
        print(f"coords from {p.name}: {len(hit)}/{len(basins)} basins matched")
        if len(hit) == len(basins):
            return df.loc[basins]
        if hit:
            print(f"  WARNING: {len(basins)-len(hit)} basins unmatched, trying next source")

    raise SystemExit(
        "No coordinate source covered every basin. Tried:\n  "
        + "\n  ".join(tried)
        + "\n\nPass one explicitly:  --coords <path>\n"
          "It needs a gauge-id column plus lat/lon (or point geometry for .gpkg).\n"
          "Or skip spatial folds with  --scheme loo."
    )


def _find_idcol(df):
    for c in ("basin", "basin_id", "gauge_id", "usgs_site_no", "site_no", "STAID", "id"):
        if c in df.columns:
            return c
    raise KeyError(f"no gauge-id column in {list(df.columns)[:12]}")


def _find_latlon(df):
    low = {c.lower(): c for c in df.columns}
    for a, b in [("lat", "lon"), ("latitude", "longitude"),
                 ("gauge_lat", "gauge_lon"), ("dec_lat_va", "dec_long_va"),
                 ("y", "x")]:
        if a in low and b in low:
            return low[a], low[b]
    return None, None


def spatial_folds(coords, k, seed=0):
    """k contiguous spatial blocks via k-means on equal-area-ish projected centroids."""
    lat = np.radians(coords["lat"].values)
    lon = np.radians(coords["lon"].values)
    lat0 = lat.mean()
    x = 6371.0 * lon * np.cos(lat0)          # km, local equirectangular
    y = 6371.0 * lat
    xy = np.column_stack([x, y])

    rng = np.random.default_rng(seed)
    cent = xy[rng.choice(len(xy), size=k, replace=False)]
    for _ in range(300):
        d = ((xy[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
        lab = d.argmin(1)
        new = np.array([xy[lab == j].mean(0) if (lab == j).any() else cent[j]
                        for j in range(k)])
        if np.allclose(new, cent):
            break
        cent = new
    return pd.Series(lab, index=coords.index, name="fold")


def write_list(path, basins):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(basins) + "\n")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=str(REPO), type=Path)
    ap.add_argument("--scheme", choices=["loo", "spatial", "both"], default="both")
    ap.add_argument("--k", type=int, default=5, help="spatial fold count")
    ap.add_argument("--metrics", default="figures/act1/act1_per_basin_metrics.csv")
    ap.add_argument("--coords", default=None, help="explicit lat/lon source")
    ap.add_argument("--min-obs", type=int, default=365)
    ap.add_argument("--drop", nargs="*", default=[],
                    help="extra basins to exclude, e.g. akmaritime_15019990")
    ap.add_argument("--eval-list", default="data/basin_lists/v3/maritime_eval_v3.txt",
                    help="the basin set folds are built from (c3 default: v3 list)")
    ap.add_argument("--exclude-zero-std",
                    default="data/basin_lists/exclude_zero_std.txt",
                    help="basins with no computable target std; excluded by default")
    ap.add_argument("--bases", nargs="*", default=["nse_v3", "R_melt", "statics_embed"])
    ap.add_argument("--anchor", action="store_true",
                    help=f"add {ANCHOR_KEY} as a low anchor on SPATIAL folds only")
    ap.add_argument("--outdir", default="configs/folds")
    ap.add_argument("--manifest", default="configs/finetune_manifest.csv")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    repo = Path(a.repo)
    mpath = Path(a.metrics)
    if not mpath.is_absolute():
        mpath = repo / mpath
    if not mpath.exists():
        raise SystemExit(f"metrics table not found: {mpath}\n"
                         "Run the notebook's build_metrics cell first.")

    drop = set(DEFAULT_DROP) | set(a.drop)

    # --- c3: the eval list defines the basin set, not a cached metrics table --
    # The metrics CSV is c2 run output; deriving folds from it lets a stale file
    # silently redefine the experiment. Read the v3 list and use the metrics
    # table only for the min-obs filter.
    eval_list = Path(a.eval_list)
    if not eval_list.is_absolute():
        eval_list = repo / eval_list
    if not eval_list.exists():
        raise SystemExit(f"eval list not found: {eval_list}")
    listed = [l.strip() for l in eval_list.read_text().splitlines()
              if l.strip() and not l.startswith("#")]
    print(f"eval list {eval_list.name}: {len(listed)} basins")

    # zero/near-zero variance basins: NH cannot compute a target std for these
    # in the fine-tune window, the per-basin loss goes NaN and the trainer dies.
    zs_path = Path(a.exclude_zero_std)
    if not zs_path.is_absolute():
        zs_path = repo / zs_path
    if zs_path.exists():
        zs = {l.strip() for l in zs_path.read_text().splitlines()
              if l.strip() and not l.startswith("#")}
        print(f"zero-std exclusions from {zs_path.name}: {len(zs)}")
        drop |= zs
    else:
        print(f"WARNING: {zs_path} not found -- no zero-std exclusion applied")

    scored = load_basins(mpath, a.min_obs, drop)
    basins = [b for b in listed if b in set(scored) and b not in drop]
    missing = [b for b in listed if b not in set(scored) and b not in drop]
    if missing:
        print(f"  {len(missing)} listed basins have no usable metrics row "
              f"and are not foldable: {missing}")
    print(f"foldable basins: {len(basins)}")
    if not basins:
        raise SystemExit("no foldable basins -- check the eval list and metrics table")

    for key in a.bases:
        if key not in BASES:
            raise SystemExit(f"unknown base {key!r}; known: {list(BASES)}")
        d = repo / "runs" / BASES[key]
        ckpt = sorted(d.glob("model_epoch*.pt"))
        if not ckpt:
            raise SystemExit(f"no checkpoint in {d} -- cannot fine-tune from it")
        print(f"base {key:<14} {BASES[key]}  ({ckpt[-1].name})")

    outdir = repo / a.outdir
    rows = []

    # ---------------- LOO
    if a.scheme in ("loo", "both"):
        sub = outdir / "loo"
        for b in basins:
            fid = b.replace("akmaritime_", "")
            train = [x for x in basins if x != b]
            write_list(sub / f"train_{fid}.txt", train)
            write_list(sub / f"val_{fid}.txt", train)
            write_list(sub / f"test_{fid}.txt", [b])
            for key in a.bases:
                fold_name = f"loo_{fid}"
                rows.append({
                    "scheme": "loo", "fold_id": fid, "n_train": len(train), "n_test": 1,
                    "base_key": key, "base_run_dir": f"runs/{BASES[key]}",
                    "model_name": key, "fold_name": fold_name,
                    "train_file": f"{a.outdir}/loo/train_{fid}.txt",
                    "val_file":   f"{a.outdir}/loo/val_{fid}.txt",
                    "test_file":  f"{a.outdir}/loo/test_{fid}.txt",
                    "run_name":   f"finetune_{key}_{fold_name}",
                })
        print(f"\nLOO: {len(basins)} folds x {len(a.bases)} bases "
              f"= {len(basins)*len(a.bases)} runs")

    # ---------------- spatial
    if a.scheme in ("spatial", "both"):
        coords = load_coords(repo, basins, a.coords)
        lab = spatial_folds(coords, a.k, a.seed)
        sub = outdir / f"spatial{a.k}"
        keys = list(a.bases) + ([ANCHOR_KEY] if a.anchor else [])
        sizes = []
        for j in range(a.k):
            fid = f"f{j+1:02d}"
            test = sorted(lab.index[lab == j])
            train = [x for x in basins if x not in set(test)]
            sizes.append(len(test))
            write_list(sub / f"train_{fid}.txt", train)
            write_list(sub / f"val_{fid}.txt", train)
            write_list(sub / f"test_{fid}.txt", test)
            for key in keys:
                fold_name = f"sp{a.k}_{fid}"
                rows.append({
                    "scheme": f"spatial{a.k}", "fold_id": fid,
                    "n_train": len(train), "n_test": len(test),
                    "base_key": key, "base_run_dir": f"runs/{BASES[key]}",
                    "model_name": key, "fold_name": fold_name,
                    "train_file": f"{a.outdir}/spatial{a.k}/train_{fid}.txt",
                    "val_file":   f"{a.outdir}/spatial{a.k}/val_{fid}.txt",
                    "test_file":  f"{a.outdir}/spatial{a.k}/test_{fid}.txt",
                    "run_name":   f"finetune_{key}_{fold_name}",
                })
        print(f"spatial{a.k}: fold sizes {sizes} x {len(keys)} bases "
              f"= {a.k*len(keys)} runs")

    man = pd.DataFrame(rows)
    mp = repo / a.manifest
    mp.parent.mkdir(parents=True, exist_ok=True)
    man.to_csv(mp, index=False)

    dupes = man["run_name"].duplicated().sum()
    print(f"\nmanifest -> {mp}")
    print(f"  {len(man)} rows, {man['run_name'].nunique()} unique run names"
          + (f"  !! {dupes} DUPLICATES" if dupes else ""))
    print(man.groupby(["scheme", "base_key"]).size().to_string())
    print(f"\nsbatch --array=1-{len(man)}%20 slurm/finetune_array.slurm")


if __name__ == "__main__":
    main()
