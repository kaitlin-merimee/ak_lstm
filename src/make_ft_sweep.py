#!/usr/bin/env python3
"""
make_ft_sweep.py — fine-tune hyperparameter sweep on a basin subset.

Motivation: the Act-3 fine-tune runs swing dispersion (alpha) from ~1.2
(over-spread) to ~0.8 (under-spread), so the dispersion error barely improves
even though NSE does. That is overshoot, and dNSE tracks the change in
dispersion error at r ~= -0.9. This sweep tests three gentler recipes against
the one already run, so the sequential-fine-tuning arm is fairly tuned before
it is compared to joint training.

Arms:
  A  lr 1e-5, 8 ep, modules head,lstm   <- what already ran (the control)
  B  lr 2e-6, 8 ep, modules head,lstm   <- 5x gentler
  C  lr 1e-5, 3 ep, modules head,lstm   <- fewer steps
  D  lr 1e-5, 8 ep, modules head        <- LSTM frozen (the planned check
                                           from the v8 handoff, never run)

Arm D is the one most directly aimed at the mechanism: with the recurrent
weights frozen the model cannot re-learn dispersion from one gauge's record,
only recalibrate the output mapping.

Basin subset defaults to 12 gauges spanning the zero-shot skill range, so the
sweep sees both the basins fine-tuning rescued and the ones it damaged. Picking
only good or only bad basins would answer the wrong question.

Writes configs to configs/ft_sweep/ and configs/ft_sweep_manifest.txt, then you
submit with slurm/finetune_array.slurm (which already does finetune -> locate
run dir -> evaluate, and is idempotent).

Usage:
    python src/make_ft_sweep.py --dry-run
    python src/make_ft_sweep.py
    python src/make_ft_sweep.py --n-basins 20 --backbone-run <run_dir>
"""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm")

# arm -> (lr, epochs, finetune_modules)
ARMS = {
    "a_lr1e5_ep8_full":   ("1e-5", 8, "head,lstm"),
    "b_lr2e6_ep8_full":   ("2e-6", 8, "head,lstm"),
    "c_lr1e5_ep3_full":   ("1e-5", 3, "head,lstm"),
    "d_lr1e5_ep8_headonly": ("1e-5", 8, "head"),
}


def pick_basins(repo: Path, n: int, paired_csv: str, base: str):
    """Spread the subset across the zero-shot skill range, not just the failures."""
    p = repo / paired_csv
    if not p.exists():
        sys.exit(f"{p} not found — run act3_kge.py first, or pass --basins explicitly")
    d = pd.read_csv(p)
    d = d[(d.base == base) & (d.scheme == "loo")].dropna(subset=["NSE_zs", "NSE_ft"])
    if d.empty:
        sys.exit(f"no loo rows for base={base} in {p}")
    d = d.sort_values("NSE_zs").reset_index(drop=True)
    # even quantile spacing over zero-shot skill
    idx = [round(i * (len(d) - 1) / (n - 1)) for i in range(n)]
    sel = d.loc[sorted(set(idx))]
    print(f"selected {len(sel)} basins spanning NSE_zs "
          f"{sel.NSE_zs.min():.2f} to {sel.NSE_zs.max():.2f}:")
    for _, r in sel.iterrows():
        print(f"   {r.basin:<24} NSE_zs={r.NSE_zs:7.3f}  NSE_ft={r.NSE_ft:7.3f}  "
              f"alpha_ft={r.alpha:5.2f}")
    return list(sel.basin)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--backbone-run",
                    default="runs/bench_cudalstm_h1024_wd1e5_nse_v3_1707_172539",
                    help="base run dir whose weights get fine-tuned")
    ap.add_argument("--model-name", default="nse_v3")
    ap.add_argument("--base", default="nse_v3",
                    help="which base's rows to read when picking basins")
    ap.add_argument("--paired-csv", default="figures/act3/paired_kge.csv")
    ap.add_argument("--fold-dir", default="configs/folds/loo",
                    help="where gen_folds.py wrote the per-gauge LOO lists")
    ap.add_argument("--out-dir", default="configs/ft_sweep")
    ap.add_argument("--manifest", default="configs/ft_sweep_manifest.txt")
    ap.add_argument("--n-basins", type=int, default=12)
    ap.add_argument("--basins", nargs="*", default=None,
                    help="explicit basin ids, overrides the automatic pick")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    repo = args.repo
    basins = args.basins or pick_basins(repo, args.n_basins,
                                        args.paired_csv, args.base)

    outdir = repo / args.out_dir
    if not args.dry_run:
        outdir.mkdir(parents=True, exist_ok=True)

    gen = repo / "src" / "gen_finetune_configs.py"
    if not gen.exists():
        sys.exit(f"{gen} not found")

    rows, missing = [], []
    for basin in basins:
        gid = basin.replace("akmaritime_", "")
        # gen_folds.py naming — adjust --fold-dir / the patterns if yours differ
        train = repo / args.fold_dir / f"train_{gid}.txt"
        test = repo / args.fold_dir / f"test_{gid}.txt"
        val = repo / args.fold_dir / f"val_{gid}.txt"
        if not train.exists() or not test.exists():
            missing.append(f"{basin}: expected {train.name} / {test.name} in {args.fold_dir}")
            continue
        if not val.exists():
            val = test  # NH needs a val list; eval happens at the final epoch anyway

        for arm, (lr, epochs, modules) in ARMS.items():
            fold = f"sweep{arm}_{gid}"
            out = outdir / f"ft_{args.model_name}_{fold}.yml"
            cmd = [
                sys.executable, str(gen),
                "--base-run-dir", str(repo / args.backbone_run),
                "--model-name", args.model_name,
                "--fold-name", fold,
                "--train-list", str(train),
                "--val-list", str(val),
                "--test-list", str(test),
                "--out", str(out),
                "--lr", lr,
                "--epochs", str(epochs),
                "--finetune-modules", modules,
            ]
            if args.dry_run:
                print(" ".join(cmd))
            else:
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode != 0:
                    sys.exit(f"gen_finetune_configs failed for {fold}:\n{r.stderr}")
                rows.append(str(out))

    if missing:
        print("\n!! fold lists not found:")
        for m in missing[:10]:
            print("   ", m)
        print("   Check --fold-dir and the train_/test_ naming from gen_folds.py.")
        if not args.basins:
            sys.exit("fix the fold paths before generating")

    if args.dry_run:
        print(f"\n--dry-run: {len(basins)} basins x {len(ARMS)} arms "
              f"= {len(basins)*len(ARMS)} configs, nothing written")
        return

    mf = repo / args.manifest
    mf.write_text("\n".join(rows) + "\n")
    print(f"\nwrote {len(rows)} configs to {outdir}")
    print(f"wrote {mf}")
    print(f"\nsubmit from a GRANITE login node:")
    print(f"   sbatch --array=1-{len(rows)}%20 slurm/finetune_array.slurm")
    print(f"   (point the slurm MANIFEST at {args.manifest})")
    print("\nthen score the arms:")
    print("   python src/act3_kge.py   # after extending it to glob finetune_*sweep*")


if __name__ == "__main__":
    main()
