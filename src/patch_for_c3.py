#!/usr/bin/env python
"""
patch_for_c3.py -- apply the generation-3 fixes to three scripts, in place.

  eval_alaska.py        v3 eval list; --device flag (both pin points); an
                        explicit VERIFY note on the inherited EXCLUDE_BASINS
  gen_folds.py          basin set from v3/maritime_eval_v3.txt (not the c2
                        metrics CSV); exclude_zero_std.txt loaded by default
  gen_gate_finetunes.py the six period keys written into every fine-tune config

Also creates data/basin_lists/exclude_zero_std.txt if absent.

Each edit is anchored on an exact string and is idempotent: an already-patched
file is reported and skipped, never double-edited. A .bak_prec3 copy is written
before the first edit to each file.

Usage:
    python src/patch_for_c3.py --check     # report what would change
    python src/patch_for_c3.py             # apply
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm")

# the seven basins NH could not compute a target std for in the fine-tune window
ZERO_STD = [
    "akmaritime_15056500", "akmaritime_15057596", "akmaritime_15129120",
    "akmaritime_15226620", "akmaritime_15291700", "akmaritime_15293200",
    "akmaritime_15293700",
]

# ---------------------------------------------------------------- eval_alaska
EVAL_EDITS = [
    (
        "v3 eval list",
        "MARITIME_LIST = REPO / 'data' / 'basin_lists' / 'maritime_eval.txt'",
        "MARITIME_LIST = REPO / 'data' / 'basin_lists' / 'v3' / 'maritime_eval_v3.txt'",
    ),
    (
        "device parameter on evaluate_run",
        "def evaluate_run(run_dir, force_eval=False, keep_test_basins=False):",
        "def evaluate_run(run_dir, force_eval=False, keep_test_basins=False, gpu=-1):",
    ),
    (
        "device pin in the config patch",
        "    cfg['device'] = 'cpu'",
        "    cfg['device'] = 'cpu' if gpu < 0 else f'cuda:{gpu}'",
    ),
    (
        "device pin in the eval_run call",
        "        eval_run(run_dir=run_dir, period='test', gpu=-1)",
        "        eval_run(run_dir=run_dir, period='test', gpu=gpu)",
    ),
    (
        "VERIFY note on inherited exclusions",
        "    'akmaritime_15011880': 'not a member of any spatial fold',\n"
        "    'akmaritime_15015595': 'not a member of any spatial fold',",
        "    # VERIFY under v3: the fold-membership reason came from the c2 folds.\n"
        "    # Re-check against the regenerated v3 spatial folds and drop these\n"
        "    # entries if they are now members -- stale exclusions drift denominators.\n"
        "    'akmaritime_15011880': 'not a member of any spatial fold (VERIFY under v3)',\n"
        "    'akmaritime_15015595': 'not a member of any spatial fold (VERIFY under v3)',",
    ),
]

# ------------------------------------------------------------------ gen_folds
FOLDS_OLD = """    drop = set(DEFAULT_DROP) | set(a.drop)
    basins = load_basins(mpath, a.min_obs, drop)"""

FOLDS_NEW = '''    drop = set(DEFAULT_DROP) | set(a.drop)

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
        raise SystemExit("no foldable basins -- check the eval list and metrics table")'''

FOLDS_ARG_OLD = """    ap.add_argument("--drop", nargs="*", default=[],
                    help="extra basins to exclude, e.g. akmaritime_15019990")"""

FOLDS_ARG_NEW = """    ap.add_argument("--drop", nargs="*", default=[],
                    help="extra basins to exclude, e.g. akmaritime_15019990")
    ap.add_argument("--eval-list", default="data/basin_lists/v3/maritime_eval_v3.txt",
                    help="the basin set folds are built from (c3 default: v3 list)")
    ap.add_argument("--exclude-zero-std",
                    default="data/basin_lists/exclude_zero_std.txt",
                    help="basins with no computable target std; excluded by default")"""

# ------------------------------------------------------------ gate finetunes
GATE_HELPER = '''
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
    if not text.endswith("\\n"):
        text += "\\n"
    text += "\\n# periods pinned by gen_gate_finetunes.py (c3)\\n"
    for k, v in missing.items():
        text += f'{k}: "{v}"\\n'
    cfg_path.write_text(text)
    return len(missing)


'''

GATE_ANCHOR = "def main() -> None:"

GATE_OLD = """                lines.append(str(cfg))"""

GATE_NEW = """                n_added = inject_period_keys(cfg)
                if n_added and not lines:
                    print(f"  injecting {n_added} period keys per config")
                lines.append(str(cfg))"""


# ----------------------------------------------------------------------- util
def patch_file(path: Path, edits, check: bool) -> bool:
    if not path.exists():
        print(f"MISSING {path}")
        return False
    text = path.read_text()
    original = text
    applied, already, failed = [], [], []

    for label, old, new in edits:
        if new in text:
            already.append(label)
        elif old in text:
            if text.count(old) != 1:
                failed.append(f"{label} (anchor appears {text.count(old)}x)")
                continue
            text = text.replace(old, new)
            applied.append(label)
        else:
            failed.append(f"{label} (anchor not found)")

    print(f"\n{path.name}")
    for x in applied:
        print(f"  WILL APPLY   {x}" if check else f"  applied      {x}")
    for x in already:
        print(f"  already done {x}")
    for x in failed:
        print(f"  FAILED       {x}")

    if failed:
        print("  -> not written; fix the anchors above")
        return False
    if check or text == original:
        return True

    bak = path.with_suffix(path.suffix + ".bak_prec3")
    if not bak.exists():
        shutil.copy2(path, bak)
        print(f"  backup       {bak.name}")
    path.write_text(text)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--check", action="store_true", help="report, write nothing")
    a = ap.parse_args()
    src = a.repo / "src"

    # exclusion list
    zs = a.repo / "data" / "basin_lists" / "exclude_zero_std.txt"
    if zs.exists():
        print(f"{zs.name}: exists ({len(zs.read_text().split())} entries)")
    elif a.check:
        print(f"{zs.name}: WILL CREATE with {len(ZERO_STD)} entries")
    else:
        zs.parent.mkdir(parents=True, exist_ok=True)
        zs.write_text("\n".join(ZERO_STD) + "\n")
        print(f"{zs.name}: created with {len(ZERO_STD)} entries")

    ok = True
    ok &= patch_file(src / "eval_alaska.py", EVAL_EDITS, a.check)
    ok &= patch_file(src / "gen_folds.py",
                     [("eval-list and zero-std CLI args", FOLDS_ARG_OLD, FOLDS_ARG_NEW),
                      ("basin set from the v3 eval list", FOLDS_OLD, FOLDS_NEW)],
                     a.check)
    ok &= patch_file(src / "gen_gate_finetunes.py",
                     [("period-key helper", GATE_ANCHOR, GATE_HELPER + GATE_ANCHOR),
                      ("period-key injection", GATE_OLD, GATE_NEW)],
                     a.check)

    print("\n" + ("check complete -- nothing written" if a.check
                  else ("all patches applied" if ok else "SOME PATCHES FAILED")))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
