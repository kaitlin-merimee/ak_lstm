"""Patch the v4 fine-tune gate configs after the Oct 6 smoke tests.

Fixes:
  1. device: cuda:0 explicitly. With no device set, NeuralHydrology silently
     falls back to CPU when CUDA isn't visible (smoke tasks 1 and 2). With it
     set, a job without a GPU fails fast instead of crawling for hours.
  2. validate_every: 8, so validation (monitoring only) runs once, at the
     last epoch, instead of every epoch.
  3. EA-LSTM T2: finetune_modules [head, lstm] -> [head, input_gate,
     dynamic_gates]. EA-LSTM has no `lstm` module; NH warned
     "Could not resolve ... ['lstm']" and trained the head only.

Usage (from the repo root):
  python src/patch_gate_configs_v4.py            # dry run, prints counts
  python src/patch_gate_configs_v4.py --apply    # writes, .bak_dev backups

Mirror these changes in src/gen_gate_finetunes.py before regenerating configs.
"""
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path("configs/ft_gate_v4")
EA_T2 = ["head", "input_gate", "dynamic_gates"]

apply = "--apply" in sys.argv
counts = {"files": 0, "changed": 0, "ealstm_t2": 0}

files = sorted(list(ROOT.rglob("*.yml")) + list(ROOT.rglob("*.yaml")))
for p in files:
    cfg = yaml.safe_load(p.read_text())
    new = dict(cfg)
    new["device"] = "cuda:0"
    new["validate_every"] = 8
    base = str(cfg.get("base_run_dir", ""))
    mods = cfg.get("finetune_modules", []) or []
    if "ealstm" in base and "lstm" in mods:
        new["finetune_modules"] = EA_T2
        counts["ealstm_t2"] += 1
    counts["files"] += 1
    if new != cfg:
        counts["changed"] += 1
        if apply:
            bak = p.with_name(p.name + ".bak_dev")
            if not bak.exists():
                shutil.copy2(p, bak)
            p.write_text(yaml.safe_dump(new, sort_keys=False))

print(counts, "(applied)" if apply else "(dry run; add --apply to write)")
