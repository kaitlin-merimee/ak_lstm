#!/usr/bin/env python
"""
gen_strat_configs.py — generate donor-strategy training configs from the
gate-winning backbone config, changing ONLY the donor training-basin list and
the run identifier. Every emitted config is verified against the backbone by
the nb09 §7 contract: it must differ in {train_basin_file, experiment_name}
(and validation_basin_file only if --allow-val-override) and nothing else.

Usage
-----
python src/gen_strat_configs.py \
    --backbone configs/<GATE_WINNER>.yml \
    --manifest configs/strat_manifest.txt \
    --out-dir  configs/strat \
    [--run-prefix strat] [--allow-val-override] [--dry-run]

Manifest: whitespace/tab-separated, one strategy per line, '#' comments ok
    strategy_name   /abs/path/train_list.txt   [/abs/path/val_list.txt]

The 3rd field (val list) is honored only with --allow-val-override; otherwise
every strategy inherits the backbone's validation set (recommended default: the
donor study varies the TRAIN pool, not the validation target).
"""
import argparse
import sys
from pathlib import Path

import yaml  # plain safe_load for the contract diff (preserves int keys)
from ruamel.yaml import YAML  # round-trip for emitting (keeps order/comments)

_ryaml = YAML()
_ryaml.preserve_quotes = True
_ryaml.width = 4096  # don't wrap long paths
_ryaml.indent(mapping=2, sequence=4, offset=2)  # "  - item" — matches repo config style

ALLOWED_BASE = {"train_basin_file", "experiment_name"}


def load_rt(path):
    with open(path) as f:
        return _ryaml.load(f)


def load_plain(path):
    with open(path) as f:
        return yaml.safe_load(f)


def parse_manifest(path):
    rows = []
    for ln, raw in enumerate(open(path), 1):
        s = raw.split("#", 1)[0].strip()
        if not s:
            continue
        parts = s.split()
        if len(parts) < 2:
            sys.exit(f"[manifest:{ln}] need at least 'name train_list', got: {raw!r}")
        name, train = parts[0], parts[1]
        val = parts[2] if len(parts) >= 3 else None
        rows.append((name, train, val))
    if not rows:
        sys.exit("manifest is empty")
    names = [r[0] for r in rows]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        sys.exit(f"duplicate strategy names in manifest: {sorted(dupes)}")
    return rows


def contract_check(backbone_plain, emitted_path, allowed):
    """nb09 §7: emitted must differ from backbone only within `allowed`."""
    emit = load_plain(emitted_path)
    added = set(emit) - set(backbone_plain)
    removed = set(backbone_plain) - set(emit)
    if added or removed:
        raise AssertionError(
            f"{emitted_path.name}: key set changed "
            f"(added={sorted(added)}, removed={sorted(removed)})"
        )
    changed = {k for k in backbone_plain if backbone_plain[k] != emit[k]}
    unexpected = changed - allowed
    if unexpected:
        raise AssertionError(
            f"{emitted_path.name}: unexpected changes outside contract: "
            f"{sorted(unexpected)}"
        )
    if "experiment_name" not in changed:
        raise AssertionError(
            f"{emitted_path.name}: experiment_name did not change — run id collision risk"
        )
    if "train_basin_file" not in changed:
        raise AssertionError(
            f"{emitted_path.name}: train_basin_file did not change — nothing to vary"
        )
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--run-prefix", default="strat")
    ap.add_argument("--allow-val-override", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate paths + contract without writing files")
    args = ap.parse_args()

    backbone_path = Path(args.backbone)
    if not backbone_path.is_file():
        sys.exit(f"backbone config not found: {backbone_path}")
    backbone_plain = load_plain(backbone_path)

    allowed = set(ALLOWED_BASE)
    if args.allow_val_override:
        allowed.add("validation_basin_file")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = parse_manifest(args.manifest)
    exp_names = set()
    written = []
    for name, train, val in rows:
        train_p = Path(train)
        if not train_p.is_file():
            sys.exit(f"[{name}] train list missing: {train_p}")
        if val and not args.allow_val_override:
            sys.exit(f"[{name}] val list given but --allow-val-override not set: {val}")
        if val and not Path(val).is_file():
            sys.exit(f"[{name}] val list missing: {val}")

        exp = f"{args.run_prefix}_{name}"
        if exp in exp_names:
            sys.exit(f"experiment_name collision: {exp}")
        exp_names.add(exp)

        cfg = load_rt(backbone_path)  # fresh copy each iter
        cfg["train_basin_file"] = str(train_p)
        cfg["experiment_name"] = exp
        if val and args.allow_val_override:
            cfg["validation_basin_file"] = str(Path(val))

        out_path = out_dir / f"strat_{name}.yml"
        if args.dry_run:
            tmp = out_path.with_suffix(".yml.tmp")
            with open(tmp, "w") as f:
                _ryaml.dump(cfg, f)
            changed = contract_check(backbone_plain, tmp, allowed)
            tmp.unlink()
            print(f"[dry-run OK] {out_path.name:28s} changed={sorted(changed)}")
        else:
            with open(out_path, "w") as f:
                _ryaml.dump(cfg, f)
            changed = contract_check(backbone_plain, out_path, allowed)
            print(f"[OK] {out_path.name:28s} exp={exp}  changed={sorted(changed)}")
            written.append(str(out_path))

    if not args.dry_run:
        print(f"\n{len(written)} configs written to {out_dir}/ — all pass the nb09 §7 contract.")
        print("submit manifest (config path per line):")
        for w in written:
            print(f"  {w}")


if __name__ == "__main__":
    main()
