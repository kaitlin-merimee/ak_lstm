#!/usr/bin/env python3
"""
build_run_registry.py — one CSV describing every run in runs/.

The problem this solves: run directory names encode an experiment label and a
timestamp, and nothing else. Six months in, "which runs used the NSE loss with
hidden_size 1024 and included glacier statics?" is unanswerable without opening
40 config.yml files. This reads the config that NeuralHydrology copies into each
run dir plus the on-disk state, and emits runs/REGISTRY.csv.

Query it with pandas, or grep it. Regenerate after every batch of runs.

Usage:
    python src/build_run_registry.py
    python src/build_run_registry.py --out runs/REGISTRY.csv
"""

import argparse
import re
from pathlib import Path

import pandas as pd
import yaml

STAMP = re.compile(r"_(\d{4})_(\d{6})$")

# config keys worth surfacing as columns; add as your experiments grow
KEYS = [
    "experiment_name", "model", "loss", "hidden_size", "seq_length",
    "epochs", "batch_size", "output_dropout", "predict_last_n",
    "seed", "optimizer", "number_of_basins", "dataset",
    "train_start_date", "train_end_date",
    "test_start_date", "test_end_date",
    "validation_start_date", "validation_end_date",
    "train_basin_file", "validation_basin_file", "test_basin_file",
    "package_version", "commit_hash",
]


def family(name: str) -> str:
    """Coarse experiment family from the dir-name prefix."""
    for f in ("bench", "strat", "abl", "finetune", "joint", "akonly", "gate"):
        if name.startswith(f + "_"):
            return f
    return "other"


def listlen(path):
    """Number of basins in a basin list file, if readable."""
    if not path:
        return None
    p = Path(str(path).strip())
    try:
        return sum(1 for ln in p.read_text().splitlines() if ln.strip())
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    runs = args.repo / "runs"
    out = args.out or (runs / "REGISTRY.csv")

    rows = []
    for d in sorted(runs.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        cfg_path = d / "config.yml"
        rec = {"run_dir": d.name, "family": family(d.name)}

        mm = STAMP.search(d.name)
        if mm:
            ddmm, hhmmss = mm.groups()
            rec["started"] = f"{ddmm[2:]}-{ddmm[:2]} {hhmmss[:2]}:{hhmmss[2:4]}"
            rec["stem"] = STAMP.sub("", d.name)
        else:
            rec["started"] = None
            rec["stem"] = d.name

        if cfg_path.exists():
            try:
                cfg = yaml.safe_load(cfg_path.read_text()) or {}
            except yaml.YAMLError as e:
                cfg = {}
                rec["config_error"] = str(e)[:80]
            for k in KEYS:
                v = cfg.get(k)
                if isinstance(v, (list, dict)):
                    v = str(v)[:120]
                rec[k] = v
            # things worth deriving rather than reading
            dyn = cfg.get("dynamic_inputs") or []
            sta = cfg.get("static_attributes") or []
            rec["n_dynamic"] = len(dyn)
            rec["n_static"] = len(sta)
            rec["statics"] = ",".join(sta)[:200]
            rec["has_glacier_static"] = any(
                "gla" in str(s).lower() for s in sta)
            rec["n_train_basins"] = listlen(cfg.get("train_basin_file"))
            rec["n_test_basins"] = listlen(cfg.get("test_basin_file"))
            # leakage guard: test window overlapping the training window
            try:
                ts = pd.to_datetime(cfg.get("test_start_date"), dayfirst=True)
                te = pd.to_datetime(cfg.get("train_end_date"), dayfirst=True)
                rec["test_overlaps_train"] = bool(ts < te)
            except (ValueError, TypeError):
                rec["test_overlaps_train"] = None
        else:
            rec["config_error"] = "no config.yml"

        # on-disk state
        ck = sorted(d.glob("model_epoch*.pt"))
        rec["n_checkpoints"] = len(ck)
        rec["last_checkpoint"] = ck[-1].name if ck else None
        pk = sorted(d.glob("test/model_epoch*/test_results.p"))
        rec["n_pickles"] = len(pk)
        rec["eval_epoch"] = pk[-1].parent.name if pk else None
        rec["size_mb"] = round(
            sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e6, 1)
        rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"wrote {out}  ({len(df)} runs)")

    print("\nby family:")
    print(df.family.value_counts().to_string())

    bad = df[df.test_overlaps_train == True]
    if len(bad):
        print(f"\n!! {len(bad)} runs whose test window starts before train_end_date:")
        for r in bad.run_dir.head(20):
            print("   ", r)

    noeval = df[(df.n_checkpoints > 0) & (df.n_pickles == 0)]
    if len(noeval):
        print(f"\n{len(noeval)} runs with checkpoints but no evaluation:")
        for r in noeval.run_dir.head(20):
            print("   ", r)

    dup = df[df.duplicated("stem", keep=False)].sort_values("stem")
    if len(dup):
        print(f"\n{dup.stem.nunique()} experiment stems with >1 run dir "
              f"(resubmissions — check which one you're citing):")
        for stem, g in dup.groupby("stem"):
            print(f"   {stem}: {list(g.started)}")

    big = df.nlargest(10, "size_mb")[["run_dir", "size_mb", "n_checkpoints"]]
    print(f"\ntotal {df.size_mb.sum()/1000:.1f} GB; largest runs:")
    print(big.to_string(index=False))


if __name__ == "__main__":
    main()
