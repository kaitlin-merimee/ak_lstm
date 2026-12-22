#!/usr/bin/env python3
"""
build_result_tables.py -- assemble experiment-tracking CSVs for ak_lstm.

Walks runs/*/test/model_epoch*/test_metrics.csv, joins architecture metadata
from each run's saved config.yml, and writes tracking tables.

Usage, from the repo root:

    python build_result_tables.py --inspect      # show what was found, write nothing
    python build_result_tables.py                # write tables to figures/tables/

Nothing is recomputed from raw timeseries; this only reads metrics CSVs that
nh-run evaluate already wrote, plus config.yml and output.log per run.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import yaml
except ImportError:
    sys.exit("pyyaml not available -- run inside the neuralhydrology env")


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------

# NSE/KGE bucket edges. Counts are cumulative-from-below for the first two
# and at-or-above for the rest, so they are not mutually exclusive past 0.5.
THRESHOLDS = [0.5, 0.7, 0.8]

# Candidate locations for a basin -> regime lookup. First hit that has a
# usable basin column and a usable regime column wins.
REGIME_CANDIDATES = [
    "data/qc/akmaritime_regime_labels.csv",
    "data/qc/pool_qc.csv",
    "data/qc/strategy_summary.csv",
    "data/basin_lists/regimes.csv",
]

# Fallback: derive regime membership from the donor pool list files.
REGIME_LIST_DIR = "data/basin_lists/donor_strategies"

METRIC_ALIASES = {
    "nse": "NSE",
    "kge": "KGE",
    "alpha-nse": "Alpha-NSE",
    "alpha_nse": "Alpha-NSE",
    "beta-nse": "Beta-NSE",
    "beta_nse": "Beta-NSE",
    "mse": "MSE",
    "rmse": "RMSE",
    "pearson-r": "Pearson-r",
    "pearson_r": "Pearson-r",
    "fhv": "FHV",
    "flv": "FLV",
    "fms": "FMS",
}


# --------------------------------------------------------------------------
# discovery
# --------------------------------------------------------------------------

def find_runs(repo: Path) -> list[dict]:
    """Return one record per run directory that has evaluated test metrics."""
    runs_dir = repo / "runs"
    if not runs_dir.is_dir():
        sys.exit(f"no runs/ directory under {repo}")

    found = []
    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        if run_dir.name.startswith("_archive") or run_dir.name.startswith("smoke"):
            continue
        ak = run_dir / "alaska_eval_metrics.csv"
        if ak.is_file():
            found.append({"run": run_dir.name, "path": run_dir, "metrics_file": ak})
            continue
        metric_files = sorted(run_dir.glob("test/model_epoch*/test_metrics.csv"))
        if not metric_files:
            found.append({"run": run_dir.name, "path": run_dir, "metrics_file": None})
            continue
        metric_files.sort(key=lambda p: p.parent.name)
        found.append({"run": run_dir.name, "path": run_dir, "metrics_file": metric_files[-1]})
    return found


def load_metrics(path: Path) -> pd.DataFrame | None:
    """Read an nh test_metrics.csv into basin-indexed columns with known names."""
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        print(f"  ! could not read {path}: {exc}", file=sys.stderr)
        return None
    if df.empty:
        return None

    # locate the basin column
    basin_col = None
    for cand in df.columns:
        if str(cand).strip().lower() in {"basin", "basin_id", "gauge_id", "unnamed: 0"}:
            basin_col = cand
            break
    if basin_col is None:
        basin_col = df.columns[0]
    df = df.rename(columns={basin_col: "basin"})

    # normalise metric column names
    renames = {}
    for col in df.columns:
        if col == "basin":
            continue
        key = str(col).strip().lower()
        if key in METRIC_ALIASES:
            renames[col] = METRIC_ALIASES[key]
    df = df.rename(columns=renames)

    df["basin"] = df["basin"].astype(str).str.strip()
    for col in df.columns:
        if col != "basin":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# --------------------------------------------------------------------------
# metadata
# --------------------------------------------------------------------------

def read_config(run_dir: Path) -> dict:
    cfg_path = run_dir / "config.yml"
    if not cfg_path.is_file():
        return {}
    try:
        with open(cfg_path) as fh:
            cfg = yaml.safe_load(fh) or {}
    except Exception:  # noqa: BLE001
        return {}
    return cfg if isinstance(cfg, dict) else {}


def _listlen(value) -> int | float:
    if isinstance(value, (list, tuple)):
        return len(value)
    if isinstance(value, dict):
        return sum(len(v) if isinstance(v, (list, tuple)) else 1 for v in value.values())
    if value is None:
        return np.nan
    return 1


def arch_fields(cfg: dict, run_name: str) -> dict:
    """Architecture / training knobs, from config where present."""
    out = {
        "model": cfg.get("model"),
        "hidden_size": cfg.get("hidden_size"),
        "loss": cfg.get("loss"),
        "output_dropout": cfg.get("output_dropout"),
        "seq_length": cfg.get("seq_length"),
        "batch_size": cfg.get("batch_size"),
        "learning_rate": _fmt_lr(cfg.get("learning_rate")),
        "epochs": cfg.get("epochs"),
        "max_updates_per_epoch": cfg.get("max_updates_per_epoch"),
        "n_static_attributes": _listlen(cfg.get("static_attributes")),
        "n_dynamic_inputs": _listlen(cfg.get("dynamic_inputs")),
        "statics_embedding": bool(cfg.get("statics_embedding")),
        "train_basin_file": _basename(cfg.get("train_basin_file")),
        "validation_basin_file": _basename(cfg.get("validation_basin_file")),
        "test_basin_file": _basename(cfg.get("test_basin_file")),
        "train_start_date": cfg.get("train_start_date"),
        "train_end_date": cfg.get("train_end_date"),
        "test_start_date": cfg.get("test_start_date"),
        "test_end_date": cfg.get("test_end_date"),
    }

    # weight decay is passed on the CLI in this repo, so fall back to the name
    wd = cfg.get("weight_decay")
    if wd is None:
        m = re.search(r"wd(\d)e(\d+)", run_name)
        wd = float(f"{m.group(1)}e-{m.group(2)}") if m else np.nan
    out["weight_decay"] = wd
    return out


def _fmt_lr(lr):
    """learning_rate may be a scalar or an epoch->value dict."""
    if isinstance(lr, dict):
        return ";".join(f"{k}:{v}" for k, v in sorted(lr.items(), key=lambda kv: str(kv[0])))
    return lr


def _basename(value):
    return Path(str(value)).name if value else None


VAL_LINE = re.compile(r"Median validation metrics:\s*(.+)$")


def final_validation(run_dir: Path) -> dict:
    """Last-epoch median validation metrics, parsed from output.log.

    This is performance on validation_basin_file over the validation period --
    for the donor-pool models that is held-out donor basins, which is the
    closest thing on disk to 'how it did in its own domain'. It is NOT a
    temporal-split test.
    """
    log = run_dir / "output.log"
    if not log.is_file():
        return {}
    last = None
    try:
        with open(log, errors="ignore") as fh:
            for line in fh:
                m = VAL_LINE.search(line)
                if m:
                    last = m.group(1)
    except Exception:  # noqa: BLE001
        return {}
    if not last:
        return {}

    out = {}
    for chunk in last.split(","):
        if ":" not in chunk:
            continue
        key, _, val = chunk.partition(":")
        key = key.strip()
        canon = METRIC_ALIASES.get(key.lower(), key)
        try:
            out[f"val_{canon}"] = float(val.strip())
        except ValueError:
            continue
    return out


# --------------------------------------------------------------------------
# run classification
# --------------------------------------------------------------------------

TS = r"_\d{4}_\d{6}$"

def classify(run_name: str) -> dict:
    """Split a run directory name into family and grouping keys."""
    stem = re.sub(TS, "", run_name)

    if stem.startswith("bench_"):
        return {"family": "benchmark", "base": stem, "protocol": "zero-shot",
                "group": stem, "target": None, "arm": None}

    if stem.startswith("strat_joint") or stem.startswith("joint_"):
        fold = _grab(r"(sp5f0\d|f0\d)", stem)
        return {"family": "joint", "base": "joint", "protocol": "joint",
                "group": "joint", "target": fold, "arm": None}

    if stem.startswith("akonly"):
        fold = _grab(r"(sp5f0\d|f0\d)", stem)
        return {"family": "alaska-only", "base": "akonly", "protocol": "akonly",
                "group": "akonly", "target": fold, "arm": None}

    if stem.startswith("strat_"):
        return {"family": "donor-pool", "base": stem, "protocol": "zero-shot",
                "group": stem, "target": None, "arm": None}

    if stem.startswith("abl_"):
        return {"family": "ablation", "base": stem, "protocol": "zero-shot",
                "group": stem, "target": None, "arm": None}

    if stem.startswith("finetune_"):
        body = stem[len("finetune_"):]

        m = re.match(r"(?P<base>.+?)_sweep(?P<arm>[a-z])_(?P<params>.+?)_(?P<target>\d{7,9})$", body)
        if m:
            return {"family": "finetune", "base": m.group("base"),
                    "protocol": "sweep",
                    "group": f"{m.group('base')}|sweep{m.group('arm')}_{m.group('params')}",
                    "target": m.group("target"),
                    "arm": f"sweep{m.group('arm')}_{m.group('params')}"}

        m = re.match(r"(?P<base>.+?)_loo_(?P<target>\d{7,9})(?:_(?P<tag>\w+))?$", body)
        if m:
            base = m.group("base") + (f"_{m.group('tag')}" if m.group("tag") else "")
            return {"family": "finetune", "base": base, "protocol": "LOO",
                    "group": f"{base}|LOO", "target": m.group("target"),
                    "arm": None}

        m = re.match(r"(?P<base>.+?)_sp5_(?P<fold>f\d+)$", body)
        if m:
            return {"family": "finetune", "base": m.group("base"), "protocol": "sp5",
                    "group": f"{m.group('base')}|sp5", "target": m.group("fold"),
                    "arm": None}

        return {"family": "finetune", "base": body, "protocol": "other",
                "group": f"{body}|other", "target": None, "arm": None}

    if stem.startswith("bench_"):
        return {"family": "benchmark", "base": stem, "protocol": "zero-shot",
                    "group": stem, "target": None, "arm": None}
    
    if stem.startswith("lookback_"):
        return {"family": "benchmark", "base": stem, "protocol": "zero-shot",
                    "group": stem, "target": None, "arm": None}
    
    if stem.startswith("temporal_"):
        return {"family": "temporal", "base": stem, "protocol": "temporal",
                    "group": stem, "target": None, "arm": None}

    return {"family": "other", "base": stem, "protocol": None,
                "group": stem, "target": None, "arm": None}

def _grab(pattern: str, text: str):
    m = re.search(pattern, text)
    return m.group(1) if m else None


# --------------------------------------------------------------------------
# summary statistics
# --------------------------------------------------------------------------

def summarise(series: pd.Series, name: str) -> dict:
    s = pd.to_numeric(series, errors="coerce").dropna()
    n = int(len(s))
    out = {f"{name}_n": n}
    if n == 0:
        for suffix in ("median", "mean", "p25", "p75", "worst", "best"):
            out[f"{name}_{suffix}"] = np.nan
        out[f"{name}_n_neg"] = 0
        out[f"{name}_n_0to0.5"] = 0
        for t in THRESHOLDS:
            out[f"{name}_n_ge{t}"] = 0
            out[f"{name}_frac_ge{t}"] = np.nan
        out[f"{name}_frac_neg"] = np.nan
        return out

    out[f"{name}_median"] = float(s.median())
    out[f"{name}_mean"] = float(s.mean())
    out[f"{name}_p25"] = float(s.quantile(0.25))
    out[f"{name}_p75"] = float(s.quantile(0.75))
    out[f"{name}_worst"] = float(s.min())
    out[f"{name}_best"] = float(s.max())

    n_neg = int((s < 0).sum())
    out[f"{name}_n_neg"] = n_neg
    out[f"{name}_frac_neg"] = n_neg / n
    out[f"{name}_n_0to0.5"] = int(((s >= 0) & (s < 0.5)).sum())
    for t in THRESHOLDS:
        k = int((s >= t).sum())
        out[f"{name}_n_ge{t}"] = k
        out[f"{name}_frac_ge{t}"] = k / n
    return out


def summarise_frame(df: pd.DataFrame) -> dict:
    """Full metric summary for one pooled set of basins."""
    out = {"n_basins": int(df["basin"].nunique())}
    for metric in ("NSE", "KGE", "NSE_ow", "KGE_ow"):
        if metric in df.columns:
            out.update(summarise(df[metric], metric))
    for metric in ("Alpha-NSE", "Beta-NSE", "alpha", "beta", "beta_ow", "r"):
        if metric in df.columns:
            vals = pd.to_numeric(df[metric], errors="coerce").dropna()
            key = metric.replace("-", "_").lower()
            out[f"{key}_median"] = float(vals.median()) if len(vals) else np.nan
            if metric == "Alpha-NSE" and len(vals):
                out["median_abs_alpha_minus_1"] = float((vals - 1).abs().median())
    for col in ("dNSE_clim", "dNSE_clim_ow"):
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            tag = "frac_beats_clim_ow" if col.endswith("_ow") else "frac_beats_clim"
            out[tag] = float((s > 0).mean()) if len(s) else np.nan
    return out


# --------------------------------------------------------------------------
# regimes
# --------------------------------------------------------------------------

def load_regimes(repo: Path) -> tuple[pd.Series | None, str]:
    """basin -> regime label. Returns (series, provenance string)."""
    for rel in REGIME_CANDIDATES:
        path = repo / rel
        if not path.is_file():
            continue
        try:
            df = pd.read_csv(path)
        except Exception:  # noqa: BLE001
            continue
        basin_col = _first_match(df.columns, ("basin", "basin_id", "gauge_id"))
        regime_col = _first_match(df.columns, ("regime", "regime_class", "strategy",
                                               "class", "pool", "cluster"))
        if basin_col and regime_col:
            ser = (df.set_index(df[basin_col].astype(str).str.strip())[regime_col]
                     .astype(str).str.strip())
            ser = ser[~ser.index.duplicated(keep="first")]
            return ser, f"{rel} [{basin_col} -> {regime_col}]"

    # fallback: donor pool membership lists
    list_dir = repo / REGIME_LIST_DIR
    if list_dir.is_dir():
        mapping = {}
        for txt in sorted(list_dir.glob("*.txt")):
            label = txt.stem
            if "rand" in label.lower():
                continue
            for line in txt.read_text(errors="ignore").splitlines():
                b = line.strip()
                if b:
                    mapping.setdefault(b, label)
        if mapping:
            return pd.Series(mapping, name="regime"), f"{REGIME_LIST_DIR}/*.txt (pool membership)"

    return None, "not found"


def _first_match(columns, names):
    lowered = {str(c).strip().lower(): c for c in columns}
    for n in names:
        if n in lowered:
            return lowered[n]
    return None


def regime_breakdown(df: pd.DataFrame, group_cols: dict) -> list[dict]:
    rows = []
    for regime, sub in df.groupby("regime", dropna=True):
        row = dict(group_cols)
        row["regime"] = regime
        row.update(summarise_frame(sub))
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------

def build(repo: Path, inspect: bool, basin_file: str | None = None,
          suffix: str = "") -> None:
    records = find_runs(repo)
    evaluated = [r for r in records if r["metrics_file"] is not None]
    missing = [r for r in records if r["metrics_file"] is None]

    print(f"run dirs scanned      : {len(records)}")
    print(f"with test metrics     : {len(evaluated)}")
    print(f"without test metrics  : {len(missing)}")
    if missing and inspect:
        for r in missing[:20]:
            print(f"    no test/  {r['run']}")
        if len(missing) > 20:
            print(f"    ... and {len(missing) - 20} more")

    keep = None
    if basin_file:
        bp = Path(basin_file)
        if not bp.is_absolute():
            bp = repo / bp
        if not bp.is_file():
            sys.exit(f"--basins file not found: {bp}")
        keep = {ln.strip() for ln in bp.read_text().splitlines() if ln.strip()}
        print(f"basin filter          : {bp.name} ({len(keep)} ids)")

    regimes, regime_src = load_regimes(repo)
    print(f"regime lookup         : {regime_src}")

    per_basin = []
    run_rows = []

    for rec in evaluated:
        met = load_metrics(rec["metrics_file"])
        if met is None:
            continue
        if keep is not None:
            met = met[met["basin"].isin(keep)]
            if met.empty:
                continue
        cfg = read_config(rec["path"])
        cls = classify(rec["run"])

        tidy = met.copy()
        tidy["run"] = rec["run"]
        for k, v in cls.items():
            tidy[k] = v
        if regimes is not None:
            tidy["regime"] = tidy["basin"].map(regimes).fillna("unclassified")
        else:
            tidy["regime"] = np.nan
        per_basin.append(tidy)

        row = {"run": rec["run"], **cls}

        parent = rec["metrics_file"].parent.name
        row["epoch_evaluated"] = (parent.replace("model_epoch", "")
                                  if parent.startswith("model_epoch") else "")
        row["metrics_source"] = rec["metrics_file"].name

        row.update(arch_fields(cfg, rec["run"]))
        row.update(final_validation(rec["path"]))
        row.update(summarise_frame(met))
        run_rows.append(row)

    if not per_basin:
        sys.exit("no evaluated runs found -- nothing to write")

    basins = pd.concat(per_basin, ignore_index=True)
    runs = pd.DataFrame(run_rows)

    if keep is not None:
        seen = set(basins["basin"].unique())
        absent = sorted(keep - seen)
        if absent:
            print(f"  note: {len(absent)} whitelisted basins never appear in any "
                  f"evaluated run: {', '.join(absent[:6])}"
                  f"{' ...' if len(absent) > 6 else ''}")

    if inspect:
        print("\nmetric columns seen across test_metrics.csv files:")
        cols = sorted({c for c in basins.columns} - {"run", "basin", "regime",
                                                     "family", "base", "protocol",
                                                     "group", "target", "arm"})
        print("   ", ", ".join(cols))
        print("\nruns per family:")
        print(runs["family"].value_counts().to_string())
        print("\nregime coverage of evaluated basins:")
        if basins["regime"].notna().any():
            print(basins.drop_duplicates("basin")["regime"]
                        .value_counts(dropna=False).to_string())
        else:
            print("    none -- regime columns will be empty")
        print("\n--inspect set, no files written")
        return

    outdir = repo / "figures" / "tables"
    outdir.mkdir(parents=True, exist_ok=True)

    # ---- pooled group summaries ------------------------------------------
    group_rows = []
    for gkey, sub in basins.groupby("group"):
        first = sub.iloc[0]
        row = {
            "group": gkey,
            "family": first["family"],
            "base": first["base"],
            "protocol": first["protocol"],
            "arm": first["arm"],
            "n_runs": int(sub["run"].nunique()),
        }
        row.update(summarise_frame(sub))
        group_rows.append(row)
    groups = pd.DataFrame(group_rows)

    # architecture columns, taken from the first run in each group
    arch_cols = ["model", "hidden_size", "loss", "output_dropout", "weight_decay",
                 "seq_length", "batch_size", "learning_rate", "epochs",
                 "n_static_attributes", "n_dynamic_inputs", "statics_embedding",
                 "train_basin_file", "validation_basin_file", "test_basin_file",
                 "test_start_date", "test_end_date"]
    arch_cols = [c for c in arch_cols if c in runs.columns]
    val_cols = [c for c in runs.columns if c.startswith("val_")]
    arch_lookup = (runs.sort_values("run")
                       .groupby("group")[arch_cols + val_cols]
                       .first().reset_index())
    groups = groups.merge(arch_lookup, on="group", how="left")

    # placeholder columns for the temporal ceiling runs (not yet run)
    for col in ("temporal_test_available", "temporal_NSE_median", "temporal_KGE_median"):
        groups[col] = False if col.endswith("available") else np.nan

    # ---- table 1: benchmarks / architectures -----------------------------
    t1 = groups[groups["family"].isin(["benchmark", "ablation"])].copy()
    t1 = t1.sort_values("NSE_median", ascending=False)
    if not t1.empty:
        t1["is_chosen_backbone"] = t1["group"].str.contains("h1024_wd1e5_nse_v3")
        t1.insert(0, "rank_by_NSE_median", range(1, len(t1) + 1))
    _write(t1, outdir / f"t1_benchmarks_architecture{suffix}.csv")

    # ---- table 2: donor pools -------------------------------------------
    t2 = groups[groups["family"] == "donor-pool"].copy()
    if not t2.empty:
        t2["pool_selection"] = t2["base"].map(_pool_selection)
        t2["size_matched_control_for"] = t2["base"].map(_control_pair)
        t2 = t2.sort_values("NSE_median", ascending=False)
    _write(t2, outdir / f"t2_donor_pools{suffix}.csv")

    # ---- table 3: fine-tuned / transfer ---------------------------------
    t3 = groups[groups["family"].isin(["finetune", "joint", "alaska-only", "temporal"])].copy()
    t3["is_ceiling"] = t3["family"] == "temporal"
    t3["is_in_sample"] = t3["family"] == "joint"
    t3 = t3.sort_values(["family", "base", "protocol", "arm"], na_position="first")
    _write(t3, outdir / f"t3_finetune_transfer{suffix}.csv")

    # ---- supporting tables ----------------------------------------------
    _write(runs.sort_values(["family", "run"]), outdir / f"t0_all_runs{suffix}.csv")
    _write(basins, outdir / f"per_basin_long{suffix}.csv")

    if basins["regime"].notna().any():
        regime_rows = []
        for gkey, sub in basins.groupby("group"):
            first = sub.iloc[0]
            regime_rows.extend(regime_breakdown(
                sub.dropna(subset=["regime"]),
                {"group": gkey, "family": first["family"], "base": first["base"],
                 "protocol": first["protocol"], "arm": first["arm"]},
            ))
        _write(pd.DataFrame(regime_rows), outdir / f"t4_by_regime{suffix}.csv")
    else:
        print("  (skipped t4_by_regime.csv -- no basin->regime lookup found)")

    print(f"\nwrote tables to {outdir}")


_POOL_SELECTION = {
    "R_melt": "melt-dominated regime match",
    "R_rain": "rain-dominated regime match",
    "R_snow": "snow-dominated regime match",
    "S9_oracle_signature": "oracle: flow-signature similarity to AK targets",
}


def _pool_selection(base: str):
    for key, desc in _POOL_SELECTION.items():
        if key in base:
            return desc
    if "rand" in base:
        return "random draw, size-matched control"
    return None


def _control_pair(base: str):
    m = re.search(r"rand_n\d+_for_(\w+)", base)
    return f"R_{m.group(1)}" if m else None


def _write(df: pd.DataFrame, path: Path) -> None:
    if df is None or df.empty:
        print(f"  (empty, not written) {path.name}")
        return
    df.to_csv(path, index=False)
    print(f"  {path.name:38s} {len(df):5d} rows")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".", help="repo root (default: cwd)")
    ap.add_argument("--inspect", action="store_true",
                    help="report what was found and exit without writing")
    ap.add_argument("--basins", default=None,
                    help="restrict every table to the basin ids in this file "
                         "(e.g. data/basin_lists/maritime_eval_91.txt). Strongly "
                         "recommended -- otherwise runs evaluated on different "
                         "gauge sets are not comparable.")
    ap.add_argument("--suffix", default="",
                    help="appended to output filenames, e.g. _91")
    args = ap.parse_args()
    build(Path(args.repo).resolve(), args.inspect,
          basin_file=args.basins, suffix=args.suffix)


if __name__ == "__main__":
    main()
