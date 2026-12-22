#!/usr/bin/env python
"""
make_temporal_configs.py — build the §9c temporal-split ceiling runs.

Design (handoff §9c): train 1981–2010 on donors + ALL maritime AK gauges, test
2010–2015 at those same gauges. The model has seen each target basin's own
history, so this is NOT PUB and must never be reported as the headline. It bounds
what is achievable with these forcings, which is what makes the spatial numbers
interpretable.

Two things differ from every other config in the repo and both are deliberate:

  1. test_start_date is forced to 01/10/2010. The backbone carries 01/10/1981,
     which is harmless when AK gauges are absent from training but would be a
     total leak here. This is the same field that leaked into the 44 sweep runs.
  2. train and test basin sets overlap by design. joint_array.slurm's pre-flight
     aborts on that, correctly, for folds — so these runs use
     slurm/temporal_array.slurm, which asserts the overlap is complete and
     intentional rather than partial and accidental.

Usage
-----
    python src/make_temporal_configs.py --dry-run
    python src/make_temporal_configs.py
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

ALLOWED = {"experiment_name", "train_basin_file", "test_basin_file",
           "test_start_date"}

TEST_START = "01/10/2010"


def read_list(p: Path) -> list[str]:
    if not p.is_file():
        sys.exit(f"basin list not found: {p}")
    return [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--backbones", nargs="+",
                    default=["configs/bench_cudalstm_h1024_wd1e5_nse_v3.yml",
                             "configs/strat/strat_R_melt.yml"],
                    help="one config per ceiling run")
    ap.add_argument("--ak-list", default="data/basin_lists/maritime_eval_91.txt")
    ap.add_argument("--out-dir", default="configs/temporal")
    ap.add_argument("--list-dir", default="data/basin_lists/temporal")
    ap.add_argument("--manifest", default="configs/temporal_array_manifest.txt")
    ap.add_argument("--weight-decay", default="1e-5")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    ak_path = repo / args.ak_list
    ak = read_list(ak_path)
    print(f"AK test gauges : {len(ak)} from {args.ak_list}")

    planned, rows, lists = [], [], []

    for bb_rel in args.backbones:
        bb = repo / bb_rel
        if not bb.is_file():
            sys.exit(f"backbone not found: {bb}")
        base = yaml.safe_load(bb.read_text())

        donors_path = Path(str(base["train_basin_file"]))
        donors = read_list(donors_path)
        overlap = sorted(set(donors) & set(ak))
        combined = donors + [b for b in ak if b not in set(donors)]

        tag = base["experiment_name"]
        for pref in ("bench_cudalstm_h1024_wd1e5_", "bench_", "strat_"):
            if tag.startswith(pref):
                tag = tag[len(pref):]
                break
        name = f"temporal_{tag}"

        train_list = repo / args.list_dir / f"{name}_train.txt"
        lists.append((train_list, combined))

        changes = {
            "train_basin_file": str(train_list),
            "test_basin_file": str(ak_path),
            "test_start_date": TEST_START,
        }

        cfg = _ryaml.load(bb.read_text())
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

        planned.append((name, cfg, len(donors), len(combined), len(overlap)))
        rows.append((f"{args.out_dir}/{name}.yml", args.weight_decay))

        print(f"\n{name}")
        print(f"  from            : {bb_rel}")
        print(f"  donors          : {len(donors):6d}  ({donors_path.name})")
        print(f"  + AK gauges     : {len(combined) - len(donors):6d} new "
              f"({len(overlap)} already present)")
        print(f"  train total     : {len(combined):6d}")
        print(f"  test            : {len(ak):6d}  (subset of train, by design)")
        print(f"  test window     : {TEST_START} - {base['test_end_date']}")
        print(f"  validation      : {Path(str(base['validation_basin_file'])).name} "
              f"(inherited, donors only)")
        print(f"  epochs / loss   : {base['epochs']} / {base['loss']}")

    if args.dry_run:
        print("\n-- dry run, nothing written")
        return

    (repo / args.list_dir).mkdir(parents=True, exist_ok=True)
    for path, ids in lists:
        path.write_text("\n".join(ids) + "\n")
        print(f"\nwrote {path.relative_to(repo)} ({len(ids)} basins)")

    out_dir = repo / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, cfg, *_ in planned:
        with open(out_dir / f"{name}.yml", "w") as fh:
            _ryaml.dump(cfg, fh)
        print(f"wrote {args.out_dir}/{name}.yml")

    man = repo / args.manifest
    man.write_text("\n".join(f"{c} {w}" for c, w in rows) + "\n")
    print(f"wrote {man.relative_to(repo)} ({len(rows)} lines)")


if __name__ == "__main__":
    main()
