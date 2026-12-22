#!/usr/bin/env python
"""
gen_finetune_configs.py — build a NeuralHydrology fine-tune config from a
completed pretrained run. A finetune config is a *delta* applied on top of the
base run's config: it must specify ONLY what changes (base_run_dir, which
modules to unfreeze, the reduced LR/epochs, the target basin lists, and a run
id). Architecture/inputs/data_dir are inherited from base_run_dir and must NOT
be redefined here, or NH will error on mismatch.

This is the machinery the k-fold stage reuses (3 models x 5 folds); the smoke
is just one invocation of it.

Single-run usage (the smoke):
    python src/gen_finetune_configs.py \
        --base-run-dir runs/bench_cudalstm_h1024_wd1e5_nse_v3_1707_172539 \
        --model-name   nse_v3 \
        --fold-name    smoke \
        --train-list   data/basin_lists/folds/smoke_ft_train.txt \
        --val-list     data/basin_lists/folds/smoke_ft_val.txt \
        --test-list    data/basin_lists/folds/smoke_ft_test.txt \
        --epochs 3 --lr 5e-5 \
        --out configs/finetune/finetune_nse_v3_smoke.yml

Pre-flight (raises before writing): base_run_dir exists and holds >=1
model_epoch*.pt; all three basin lists exist and are non-empty; epochs small
enough to be a finetune not a retrain (warns if >15).
"""
import argparse
import sys
from pathlib import Path

from ruamel.yaml import YAML

_ryaml = YAML()
_ryaml.preserve_quotes = True
_ryaml.width = 4096
_ryaml.indent(mapping=2, sequence=4, offset=2)

VALID_MODULES = {"embedding_net", "lstm", "head", "hindcast_lstm", "forecast_lstm"}


def _nonempty_list(p: Path) -> int:
    n = sum(1 for ln in open(p) if ln.strip())
    if n == 0:
        sys.exit(f"basin list is empty: {p}")
    return n


def preflight(base_run_dir: Path, train: Path, val: Path, test: Path,
              modules, epochs: int):
    if not base_run_dir.is_dir():
        sys.exit(f"base_run_dir not found: {base_run_dir}")
    ckpts = sorted(base_run_dir.glob("model_epoch*.pt"))
    if not ckpts:
        sys.exit(f"no model_epoch*.pt checkpoint in {base_run_dir} — "
                 f"finetune has nothing to load. Did the base run save weights?")
    for label, p in (("train", train), ("val", val), ("test", test)):
        if not p.is_file():
            sys.exit(f"{label} list missing: {p}")
    bad = set(modules) - VALID_MODULES
    if bad:
        sys.exit(f"unknown finetune_modules {sorted(bad)}; valid: {sorted(VALID_MODULES)}")
    if epochs > 15:
        print(f"[warn] epochs={epochs} is large for a finetune — intended?", file=sys.stderr)
    return ckpts[-1].name


def make_cfg(base_run_dir, modules, lr, epochs, train, val, test, exp_name,
             max_updates=None, device=None):
    from ruamel.yaml.comments import CommentedMap, CommentedSeq
    cfg = CommentedMap()
    cfg["base_run_dir"] = str(base_run_dir)
    seq = CommentedSeq(modules)
    cfg["finetune_modules"] = seq
    lr_map = CommentedMap()
    lr_map[0] = float(lr)
    cfg["learning_rate"] = lr_map
    cfg["epochs"] = int(epochs)
    if max_updates is not None:
        cfg["max_updates_per_epoch"] = int(max_updates)
    if device is not None:
        cfg["device"] = device
    cfg["train_basin_file"] = str(train)
    cfg["validation_basin_file"] = str(val)
    cfg["test_basin_file"] = str(test)
    cfg["validate_every"] = 1
    cfg["save_weights_every"] = 1
    cfg["experiment_name"] = exp_name
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-run-dir", required=True)
    ap.add_argument("--model-name", required=True, help="label for the base model, e.g. nse_v3")
    ap.add_argument("--fold-name", required=True, help="fold id, e.g. smoke or SE_panhandle")
    ap.add_argument("--train-list", required=True)
    ap.add_argument("--val-list", required=True)
    ap.add_argument("--test-list", required=True)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--finetune-modules", default="head,lstm",
                    help="comma-separated subset of {embedding_net,lstm,head}")
    ap.add_argument("--max-updates", type=int, default=None,
                    help="override max_updates_per_epoch (use a small value for the smoke)")
    ap.add_argument("--device", default=None,
                    help="override device, e.g. 'cpu' or 'cuda:0' (default: inherit from base)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = Path(args.base_run_dir)
    train, val, test = map(Path, (args.train_list, args.val_list, args.test_list))
    modules = [m.strip() for m in args.finetune_modules.split(",") if m.strip()]

    last_ckpt = preflight(base, train, val, test, modules, args.epochs)
    nt, nv, nte = _nonempty_list(train), _nonempty_list(val), _nonempty_list(test)

    exp = f"finetune_{args.model_name}_{args.fold_name}"
    cfg = make_cfg(base, modules, args.lr, args.epochs, train, val, test, exp,
                   max_updates=args.max_updates, device=args.device)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        _ryaml.dump(cfg, f)

    print(f"[OK] {out}")
    print(f"     base={base.name}  (will load {last_ckpt})")
    print(f"     unfreeze={modules}  lr={args.lr}  epochs={args.epochs}")
    print(f"     basins: train={nt} val={nv} test={nte}")
    print(f"     experiment_name={exp}")


if __name__ == "__main__":
    main()
