#!/usr/bin/env python
"""
make_act1_nse_configs.py — emit the NSE-loss architecture sweep and the seed
replicates, both derived from the gate-winning backbone.

Why this exists
---------------
Act 1 as run is not an architecture comparison. Eight of the nine benchmarks
trained with `loss: MSE` and only `nse_v3` used NSE, and nse_v3 also carries a
4x lower learning-rate schedule plus `allow_subsequent_nan_losses`. Architecture,
loss, and LR schedule are fully confounded, so no architecture claim is currently
supported.

This generator holds the backbone's loss, LR schedule, epochs, dropout, seq_length,
inputs, and dates fixed and varies ONLY `model` and `hidden_size`. Weight decay is
not a config key in this repo (see src/train_custom.py) — it is passed on the CLI,
so it travels in the manifest's second column.

Every emitted config is diffed against the backbone and the run aborts if any key
outside the allowed set moved. Same contract as gen_strat_configs.py.

Usage
-----
    python src/make_act1_nse_configs.py --dry-run
    python src/make_act1_nse_configs.py

Emits configs/act1_nse/*.yml and configs/act1_nse_manifest.txt
("<config_path> <weight_decay>" — the contract joint_array.slurm already parses).
"""

import argparse
import sys
from pathlib import Path

import yaml
from ruamel.yaml import YAML

_ryaml = YAML()
_ryaml.preserve_quotes = True
_ryaml.width = 4096
_ryaml.indent(mapping=2, sequence=4, offset=2)

# keys this generator is permitted to change
ALLOWED = {"experiment_name", "model", "hidden_size", "seed"}

# (model, hidden_size, weight_decay)
ARCH_GRID = [
    ("cudalstm", 256, "1e-5"),
    ("cudalstm", 256, "1e-4"),
    ("cudalstm", 1024, "1e-4"),
    ("cudalstm", 2048, "1e-5"),
    ("cudalstm", 2048, "1e-4"),
    ("ealstm", 1024, "1e-5"),
]
# cudalstm/1024/1e-5 with NSE loss is the existing backbone — not regenerated.

SEEDS = [43, 44, 45]  # backbone already ran seed 42
BACKBONE_WD = "1e-5"


def wd_token(wd: str) -> str:
    """1e-5 -> wd1e5, matching the existing bench_* naming."""
    return "wd" + wd.replace("-", "").replace("e0", "e")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--backbone",
                    default="configs/bench_cudalstm_h1024_wd1e5_nse_v3.yml")
    ap.add_argument("--out-dir", default="configs/act1_nse")
    ap.add_argument("--manifest", default="configs/act1_nse_manifest.txt")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    bb_path = repo / args.backbone
    if not bb_path.is_file():
        sys.exit(f"backbone not found: {bb_path}")

    base = yaml.safe_load(bb_path.read_text())
    out_dir = repo / args.out_dir
    rows, planned = [], []

    def emit(name: str, changes: dict):
        cfg = _ryaml.load(bb_path.read_text())
        for k, v in changes.items():
            cfg[k] = v
        cfg["experiment_name"] = name

        check = dict(base)
        check.update(changes)
        check["experiment_name"] = name
        moved = {k for k in set(check) | set(base)
                 if str(check.get(k)) != str(base.get(k))}
        illegal = moved - ALLOWED
        if illegal:
            sys.exit(f"FATAL: {name} would change disallowed keys: {sorted(illegal)}")
        planned.append((name, sorted(moved), cfg))

    # --- architecture sweep, NSE loss held fixed --------------------------
    for model, hidden, wd in ARCH_GRID:
        name = f"bench_nse_{model}_h{hidden}_{wd_token(wd)}"
        emit(name, {"model": model, "hidden_size": hidden})
        rows.append((f"{args.out_dir}/{name}.yml", wd))

    # --- seed replicates of the backbone ----------------------------------
    for s in SEEDS:
        name = f"bench_nse_cudalstm_h1024_{wd_token(BACKBONE_WD)}_s{s}"
        emit(name, {"seed": s})
        rows.append((f"{args.out_dir}/{name}.yml", BACKBONE_WD))

    print(f"backbone : {args.backbone}")
    print(f"configs  : {len(planned)}  ({len(ARCH_GRID)} architecture + {len(SEEDS)} seed)")
    print(f"epochs   : {base['epochs']}   loss: {base['loss']}   "
          f"seq_length: {base['seq_length']}")
    print(f"test set : {Path(str(base['test_basin_file'])).name} "
          f"[{base['test_start_date']} - {base['test_end_date']}]")
    print()
    for name, moved, _ in planned:
        print(f"  {name:46s} changes: {', '.join(moved)}")

    if args.dry_run:
        print("\n-- dry run, nothing written")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, _, cfg in planned:
        with open(out_dir / f"{name}.yml", "w") as fh:
            _ryaml.dump(cfg, fh)

    man = repo / args.manifest
    man.write_text("\n".join(f"{c} {w}" for c, w in rows) + "\n")
    print(f"\nwrote {len(planned)} configs to {args.out_dir}/")
    print(f"wrote {man.relative_to(repo)} ({len(rows)} lines)")


if __name__ == "__main__":
    main()
