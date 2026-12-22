#!/usr/bin/env python
"""
make_ft_configs.py -- turn configs/finetune_manifest.csv into NH finetune configs.

Generates every config UP FRONT (one pass, fast) so a bad flag fails once here
instead of 290 times inside the array.

>>> CHECK THIS FIRST <<<
    python src/gen_finetune_configs.py --help
and reconcile CMD below with the real flag names. Then:

    python src/make_ft_configs.py --dry-run | head        # inspect commands
    python src/make_ft_configs.py --only nse_v3 --limit 1 # build one
    python src/make_ft_configs.py                         # build all
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm")

import signal
signal.signal(signal.SIGPIPE, signal.SIG_DFL)   # allow `| head` without a traceback

CMD = [
    "python", "src/gen_finetune_configs.py",
    "--base-run-dir", "{base_run_dir}",
    "--model-name",   "{model_name}",
    "--fold-name",    "{fold_name}",
    "--train-list",   "{train_file}",
    "--val-list",     "{val_file}",
    "--test-list",    "{test_file}",
    "--out",          "{cfg_path}",
]
EXTRA = ["--lr", "1e-5", "--epochs", "8",
         "--finetune-modules", "head,lstm",
         "--device", "cuda:0"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(REPO), type=Path)
    ap.add_argument("--manifest", default="configs/finetune_manifest.csv")
    ap.add_argument("--cfgdir", default="configs/finetune")
    ap.add_argument("--scheme", default=None, help="loo / spatial5")
    ap.add_argument("--only", default=None, help="single base_key")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--extra", nargs="*", default=None,
                    help="override EXTRA, e.g. --extra --device cpu")
    a = ap.parse_args()

    repo = Path(a.repo)
    man = pd.read_csv(repo / a.manifest)
    if a.scheme:
        man = man[man["scheme"] == a.scheme]
    if a.only:
        man = man[man["base_key"] == a.only]
    if a.limit:
        man = man.head(a.limit)
    if man.empty:
        raise SystemExit("manifest selection is empty")

    extra = a.extra if a.extra is not None else EXTRA
    (repo / a.cfgdir).mkdir(parents=True, exist_ok=True)

    ok, fail, cfgs = 0, [], []
    for _, r in man.iterrows():
        cfg = f"{a.cfgdir}/{r['run_name']}.yml"
        cmd = [c.format(cfg_path=cfg, **r) for c in CMD] + list(extra)
        if a.dry_run:
            print(" ".join(cmd))
            continue
        p = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
        if p.returncode == 0 and (repo / cfg).exists():
            ok += 1
            cfgs.append(cfg)
        else:
            fail.append((r["run_name"], (p.stderr or p.stdout).strip()[-400:]))
            if len(fail) == 1:
                print(f"\nFIRST FAILURE -- {r['run_name']}\n"
                      f"  cmd: {' '.join(cmd)}\n  {fail[0][1]}\n", file=sys.stderr)
                break

    if a.dry_run:
        return
    print(f"built {ok} configs, {len(fail)} failed")
    if fail:
        raise SystemExit("fix the generator flags in CMD, then rerun")

    # array manifest: one config path per line, ordered
    amp = repo / "configs/ft_array_manifest.txt"
    amp.write_text("\n".join(cfgs) + "\n")
    print(f"array manifest -> {amp}  ({len(cfgs)} lines)")
    print(f"verify:  cat -A {amp} | head -3")
    print(f"submit:  sbatch --array=1-{len(cfgs)}%20 slurm/finetune_array.slurm")


if __name__ == "__main__":
    main()
