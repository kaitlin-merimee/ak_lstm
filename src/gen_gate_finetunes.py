#!/usr/bin/env python
"""
Tier-aware fine-tune generator for the Act-2 architecture gate.

Builds LOO fine-tune configs for each clean-pool (_c2_) base model at three
freezing tiers, and writes ONE MANIFEST PER TIER so each array stays under
MaxArraySize=1000.

Tiers
-----
  T1  head                       head only            (all bases)
  T2  head,lstm                  head + LSTM          (all bases)
  T3  head,lstm,embedding_net    everything           (embedding bases ONLY)

T3 is skipped automatically for bases whose checkpoint has no embedding_net --
on those it would be byte-identical to T2. Tier membership is decided by
reading the checkpoint's state_dict keys, not by guessing from the run name.

LR and epochs are held FIXED across tiers on purpose: if LR moved with tier you
could not tell whether a tier won on capacity or on LR. Sweep LR separately,
afterwards, on the winning tier.

Adding the two in-flight runs later
-----------------------------------
Just rerun with the same command once they have model_epoch020.pt:

    python gen_gate_finetunes.py --dry-run          # confirm they appear
    python gen_gate_finetunes.py --tag round2       # generates ONLY the new ones

Existing configs are skipped (idempotent), so the second pass emits manifests
containing only the newly-eligible base x tier x fold combinations. --tag keeps
the new manifests from overwriting the first batch's.

Usage
-----
    python gen_gate_finetunes.py --dry-run
    python gen_gate_finetunes.py
    python gen_gate_finetunes.py --bases bench_c2_ealstm_lb730_1109_185207 --tag round2
"""

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm")

TIERS = {
    "t1_head":   "head",
    "t2_lstm":   "head,lstm",
    "t3_full":   "head,lstm,embedding_net",
}
TIER_NEEDS_EMBEDDING = {"t1_head": False, "t2_lstm": False, "t3_full": True}


def find_bases(runs_dir: Path, explicit: list[str] | None, epoch: int) -> list[Path]:
    """Bases eligible for the gate: a _c2_ run dir with an epoch-N checkpoint."""
    if explicit:
        cands = [runs_dir / b for b in explicit]
    else:
        cands = sorted(p for p in runs_dir.glob("*_c2_*") if p.is_dir())

    bases, skipped = [], []
    for p in cands:
        if not p.is_dir():
            skipped.append((p.name, "no such run dir"))
        elif not (p / f"model_epoch{epoch:03d}.pt").exists():
            skipped.append((p.name, f"no model_epoch{epoch:03d}.pt (still training?)"))
        else:
            bases.append(p)

    # Failed/OOM/NODE_FAIL reruns leave several dirs per model. If more than one
    # ever carries an epoch-20 checkpoint, keep only the newest -- otherwise the
    # same model silently gets two full fold sets in the manifest.
    by_stem: dict[str, Path] = {}
    for p in bases:
        parts = p.name.split("_")
        stem = "_".join(parts[:-2]) if (
            len(parts) >= 3 and parts[-1].isdigit() and parts[-2].isdigit()
        ) else p.name
        prev = by_stem.get(stem)
        if prev is None or p.name > prev.name:          # timestamps sort lexically
            if prev is not None:
                skipped.append((prev.name, f"superseded by {p.name} (same model)"))
            by_stem[stem] = p
        else:
            skipped.append((p.name, f"superseded by {prev.name} (same model)"))

    if skipped:
        print("Skipped (not eligible as a fine-tune base):")
        for name, why in skipped:
            print(f"  - {name}: {why}")
        print()
    return sorted(by_stem.values())


def has_embedding_net(base: Path, epoch: int) -> bool:
    """Read the checkpoint's top-level module names. Decides T3 eligibility."""
    import torch
    sd = torch.load(base / f"model_epoch{epoch:03d}.pt", map_location="cpu")
    return any(k.split(".")[0] == "embedding_net" for k in sd)


def find_folds(fold_dir: Path, pattern: str) -> list[tuple[str, Path, Path, Path]]:
    """
    Discover LOO folds. Handles the repo's actual prefix layout
    (train_<gauge>.txt / val_<gauge>.txt / test_<gauge>.txt) and also the
    suffix layout (<stem>_train.txt) in case anything else uses it.

    Run --dry-run first and eyeball the count -- if it is not the ~90 you
    expect, fix --fold-dir/--fold-glob rather than generating a thousand
    configs against the wrong lists.
    """
    folds = []
    for train in sorted(fold_dir.glob(pattern)):
        name = train.name
        if name.startswith("train_"):                      # prefix layout
            fid = name[len("train_"):-len(".txt")]
            val, test = fold_dir / f"val_{fid}.txt", fold_dir / f"test_{fid}.txt"
        elif name.endswith("_train.txt"):                  # suffix layout
            fid = name[:-len("_train.txt")]
            val, test = fold_dir / f"{fid}_val.txt", fold_dir / f"{fid}_test.txt"
        else:
            sys.exit(f"cannot parse fold name '{name}' -- expected "
                     f"train_<id>.txt or <id>_train.txt")

        missing = [f.name for f in (val, test) if not f.exists()]
        if missing:
            sys.exit(f"fold {fid}: missing {missing} in {fold_dir}")
        # fold_name matches the existing Act-3 convention: loo_<gauge>
        folds.append((f"{fold_dir.name}_{fid}", train, val, test))

    if not folds:
        sys.exit(f"No folds matched {fold_dir}/{pattern} -- check --fold-dir/--fold-glob.")
    return folds



# --- c3: period keys written into every fine-tune config ---------------------
# A delta config inherits its periods from the base, whose test window is the
# full 1981-2015 span the other basins fine-tune on -- so the held-out basin
# gets scored on data the model just trained on. These keys make the split
# explicit: train pre-2010 on the other basins, test 2010-2024 on the held-out
# one, matching the extended AK eval window.
PERIOD_KEYS = {
    "train_start_date": "01/10/1981",
    "train_end_date": "30/09/2010",
    "validation_start_date": "01/10/1981",
    "validation_end_date": "30/09/2010",
    "test_start_date": "01/10/2010",
    "test_end_date": "30/09/2024",
}


def inject_period_keys(cfg_path) -> int:
    """Append any missing period key to a generated config. Returns n added."""
    text = cfg_path.read_text()
    present = {k for k in PERIOD_KEYS
               if any(l.split(":", 1)[0].strip() == k for l in text.splitlines())}
    missing = {k: v for k, v in PERIOD_KEYS.items() if k not in present}
    if not missing:
        return 0
    if not text.endswith("\n"):
        text += "\n"
    text += "\n# periods pinned by gen_gate_finetunes.py (c3)\n"
    for k, v in missing.items():
        text += f'{k}: "{v}"\n'
    cfg_path.write_text(text)
    return len(missing)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--bases", nargs="*", default=None,
                    help="explicit base run-dir names; default = auto-discover *_c2_*")
    ap.add_argument("--base-epoch", type=int, default=20)
    ap.add_argument("--fold-dir", type=Path, default=None,
                    help="default <repo>/configs/folds/loo")
    ap.add_argument("--fold-glob", default="train_*.txt")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="config output root; default <repo>/configs/ft_gate")
    ap.add_argument("--tag", default="", help="suffix for manifest names, e.g. round2")
    ap.add_argument("--lr", default="1e-5")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--tiers", nargs="*", default=list(TIERS), choices=list(TIERS))
    ap.add_argument("--dry-run", action="store_true",
                    help="report the grid and write nothing")
    args = ap.parse_args()

    repo = args.repo
    runs_dir = repo / "runs"
    fold_dir = args.fold_dir or repo / "configs" / "folds" / "loo"
    out_root = args.out_dir or repo / "configs" / "ft_gate"
    gen_script = repo / "src" / "gen_finetune_configs.py"

    for p in (runs_dir, fold_dir, gen_script):
        if not p.exists():
            sys.exit(f"missing: {p}")

    bases = find_bases(runs_dir, args.bases, args.base_epoch)
    if not bases:
        sys.exit("No eligible bases found.")
    folds = find_folds(fold_dir, args.fold_glob)

    # --- report the grid BEFORE generating anything ---------------------
    emb = {b.name: has_embedding_net(b, args.base_epoch) for b in bases}
    print(f"{len(bases)} eligible base(s), {len(folds)} LOO folds\n")
    print(f"{'base':<52} {'embedding_net':>13}  tiers")
    print("-" * 90)
    for b in bases:
        tiers = [t for t in args.tiers
                 if not TIER_NEEDS_EMBEDDING[t] or emb[b.name]]
        print(f"{b.name:<52} {str(emb[b.name]):>13}  {','.join(tiers)}")
    print()

    planned = {t: sum(1 for b in bases
                      if not TIER_NEEDS_EMBEDDING[t] or emb[b.name]) * len(folds)
               for t in args.tiers}
    for t, n in planned.items():
        flag = "  <-- EXCEEDS MaxArraySize=1000, split this tier" if n > 1000 else ""
        print(f"  {t:<10} ({TIERS[t]:<24}) {n:>5} runs{flag}")
    total = sum(planned.values())
    print(f"  {'TOTAL':<10} {'':<26} {total:>5} runs")
    print(f"\n  disk if pruned to epoch {args.epochs} only: ~{total * 17 / 1024:.0f} GB")
    print(f"  disk if NOT pruned ({args.epochs} ckpts): ~{total * args.epochs * 17 / 1024:.0f} GB")
    print("  -> the prune MUST be in finetune_array.slurm, not a cleanup pass\n")

    if args.dry_run:
        print("dry run: nothing written.")
        return

    # --- generate ---------------------------------------------------------
    out_root.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""

    for tier in args.tiers:
        modules = TIERS[tier]
        lines, skipped = [], 0
        tier_dir = out_root / tier
        tier_dir.mkdir(exist_ok=True)

        for base in bases:
            if TIER_NEEDS_EMBEDDING[tier] and not emb[base.name]:
                continue
            model = base.name
            for fold_name, train, val, test in folds:
                cfg = tier_dir / f"ft_{tier}_{model}_{fold_name}.yml"
                if cfg.exists():                      # idempotent re-runs
                    skipped += 1
                    continue
                cmd = [
                    sys.executable, str(gen_script),
                    "--base-run-dir", str(base),
                    "--model-name", model,
                    "--fold-name", f"{tier}_{fold_name}",
                    "--train-list", str(train),
                    "--val-list", str(val),
                    "--test-list", str(test),
                    "--lr", args.lr,
                    "--epochs", str(args.epochs),
                    "--finetune-modules", modules,
                    "--out", str(cfg),
                ]
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode != 0:
                    sys.exit(f"gen_finetune_configs.py failed for {cfg.name}:\n"
                             f"{r.stdout}\n{r.stderr}")
                n_added = inject_period_keys(cfg)
                if n_added and not lines:
                    print(f"  injecting {n_added} period keys per config")
                lines.append(str(cfg))

        manifest = repo / "configs" / f"ft_gate_{tier}{suffix}_manifest.txt"
        if lines:
            # printf-style write, never a redirected shell loop (convention 18)
            manifest.write_text("\n".join(lines) + "\n")
            print(f"{manifest.name}: {len(lines)} tasks"
                  + (f" ({skipped} already existed, skipped)" if skipped else ""))
        else:
            print(f"{tier}: nothing new to generate ({skipped} configs already exist)")

    print("\nVerify no escape damage before submitting:")
    print(f"  cat -A configs/ft_gate_*{suffix}_manifest.txt | grep 'M-' | head")


if __name__ == "__main__":
    main()
