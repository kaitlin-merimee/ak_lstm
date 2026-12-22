#!/usr/bin/env python
"""
gen_variant_configs.py — generate backbone ABLATION configs by applying a small
set of key overrides to the gate-winning backbone. Unlike gen_strat_configs
(which varies the donor basin lists), this varies hyperparameters and leaves the
basin lists untouched, so every variant trains on the same pool as the backbone.

Each emitted config is contract-checked: it must differ from the backbone ONLY
in the keys you overrode, plus experiment_name.

Manifest: one variant per line, '#' comments ok. First token = name, remainder =
a JSON object of overrides.
    seq2seq_pln30    {"predict_last_n": 30}
    seq2seq_pln90    {"predict_last_n": 90}
    seq2seq_pln365   {"predict_last_n": 365}
    statics_embed    {"statics_embedding": {"type": "fc", "hiddens": [64], "activation": "tanh", "dropout": 0.0}}

Usage:
    python src/gen_variant_configs.py \
        --backbone configs/bench_cudalstm_h1024_wd1e5_nse_v3.yml \
        --manifest configs/ablation_manifest.txt \
        --out-dir  configs/ablation \
        [--run-prefix abl] [--dry-run]
"""
import argparse
import json
import sys
from pathlib import Path

import yaml
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq

_ryaml = YAML()
_ryaml.preserve_quotes = True
_ryaml.width = 4096
_ryaml.indent(mapping=2, sequence=4, offset=2)


def load_rt(path):
    with open(path) as f:
        return _ryaml.load(f)


def load_plain(path):
    with open(path) as f:
        return yaml.safe_load(f)


def to_ru(v):
    if isinstance(v, dict):
        m = CommentedMap()
        for k, val in v.items():
            m[k] = to_ru(val)
        return m
    if isinstance(v, list):
        s = CommentedSeq()
        for x in v:
            s.append(to_ru(x))
        return s
    return v


def parse_manifest(path):
    rows = []
    for ln, raw in enumerate(open(path), 1):
        s = raw.split("#", 1)[0].strip()
        if not s:
            continue
        parts = s.split(None, 1)
        if len(parts) != 2:
            sys.exit(f"[manifest:{ln}] expected 'name <json>', got: {raw!r}")
        name, js = parts
        try:
            ov = json.loads(js)
        except json.JSONDecodeError as e:
            sys.exit(f"[manifest:{ln}] bad JSON for {name}: {e}")
        if not isinstance(ov, dict) or not ov:
            sys.exit(f"[manifest:{ln}] overrides for {name} must be a non-empty object")
        rows.append((name, ov))
    if not rows:
        sys.exit("manifest is empty")
    names = [r[0] for r in rows]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        sys.exit(f"duplicate variant names: {sorted(dupes)}")
    return rows


def contract_check(backbone_plain, emitted_path, override_keys):
    emit = load_plain(emitted_path)
    allowed = set(override_keys) | {"experiment_name"}
    added = set(emit) - set(backbone_plain)
    removed = set(backbone_plain) - set(emit)
    changed = {k for k in backbone_plain if k in emit and backbone_plain[k] != emit[k]}
    all_changes = added | removed | changed
    unexpected = all_changes - allowed
    if unexpected:
        raise AssertionError(f"{emitted_path.name}: changes outside contract: {sorted(unexpected)}")
    if "experiment_name" not in changed:
        raise AssertionError(f"{emitted_path.name}: experiment_name did not change")
    for k in override_keys:
        if k not in all_changes:
            raise AssertionError(f"{emitted_path.name}: override '{k}' had no effect "
                                 f"(already equal to backbone?)")
    return sorted(all_changes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--run-prefix", default="abl")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    bpath = Path(args.backbone)
    if not bpath.is_file():
        sys.exit(f"backbone config not found: {bpath}")
    backbone_plain = load_plain(bpath)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    written = []
    for name, ov in parse_manifest(args.manifest):
        cfg = load_rt(bpath)
        for k, v in ov.items():
            cfg[k] = to_ru(v)
        cfg["experiment_name"] = f"{args.run_prefix}_{name}"
        out_path = out_dir / f"{args.run_prefix}_{name}.yml"

        target = out_path.with_suffix(".yml.tmp") if args.dry_run else out_path
        with open(target, "w") as f:
            _ryaml.dump(cfg, f)
        changed = contract_check(backbone_plain, target, list(ov.keys()))
        if args.dry_run:
            target.unlink()
            print(f"[dry-run OK] {out_path.name:34s} changed={changed}")
        else:
            print(f"[OK] {out_path.name:34s} changed={changed}")
            written.append(str(out_path))

    if not args.dry_run:
        print(f"\n{len(written)} configs written to {out_dir}/ — all pass the contract.")
        for w in written:
            print(f"  {w}")


if __name__ == "__main__":
    main()
