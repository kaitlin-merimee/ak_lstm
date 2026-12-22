#!/usr/bin/env python
"""
make_lookback_configs.py — §9b cold-region lookback (`seq_length`) sweep.

`seq_length: 365` appears in every run in this project and has never been varied.
It is the field's default, inherited by convention. In systems with multi-year
storage — snowpack carryover, glacier ice, permafrost-controlled groundwater —
there is a physical argument that the relevant memory is longer, and the
literature does not iterate on it.

Varies ONLY `seq_length` (and `experiment_name`) from a backbone. Optionally
extends `test_end_date`, which matters here more than anywhere else: a 730-day
warmup consumes two years of a five-year test window, so the long-lookback arms
would otherwise be scored on far fewer days than the short ones and the
comparison would not be clean.

Usage
-----
    python src/make_lookback_configs.py --dry-run
    python src/make_lookback_configs.py --test-end-date 31/12/2024
    python src/make_lookback_configs.py --backbones \
        configs/bench_cudalstm_h1024_wd1e5_nse_v3.yml configs/strat/strat_R_melt.yml

Cost scales roughly linearly with seq_length (it is the BPTT window) and so does
memory. lb730 is the practical upper end; lb3650 is exploratory, one backbone
only, run last, and may need a reduced batch size or fail outright.

Submit with slurm/bench_array.slurm — its pre-flight (train/test disjoint,
loss == NSE) is the correct guard for these.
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

ALLOWED = {"experiment_name", "seq_length", "test_end_date",
           "validation_end_date", "batch_size"}

# (label, seq_length, note)
LADDER = [
    ("lb7",    7,    "days — no seasonal memory, expect poor"),
    ("lb14",   14,   "two weeks"),
    ("lb60",   60,   "two months"),
    ("lb180",  180,  "six months"),
    # lb365 is the existing backbone — not regenerated
    ("lb730",  730,  "two years — practical upper end"),
]
EXPLORATORY = [("lb3650", 3650, "ten years — run last, one backbone, may fail")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--backbones", nargs="+",
                    default=["configs/bench_cudalstm_h1024_wd1e5_nse_v3.yml"])
    ap.add_argument("--test-end-date", default=None,
                    help="e.g. 31/12/2024. Omit to inherit the backbone's value. "
                         "Extending it also extends validation_end_date.")
    ap.add_argument("--include-exploratory", action="store_true",
                    help="also emit lb3650 (first backbone only)")
    ap.add_argument("--batch-size-long", type=int, default=None,
                    help="override batch_size for seq_length >= 730 if memory is tight")
    ap.add_argument("--out-dir", default="configs/lookback")
    ap.add_argument("--manifest", default="configs/lookback_manifest.txt")
    ap.add_argument("--weight-decay", default="1e-5")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    planned, rows = [], []

    for i, bb_rel in enumerate(args.backbones):
        bb = repo / bb_rel
        if not bb.is_file():
            sys.exit(f"backbone not found: {bb}")
        base = yaml.safe_load(bb.read_text())

        tag = base["experiment_name"]
        for pref in ("bench_cudalstm_h1024_wd1e5_", "bench_", "strat_"):
            if tag.startswith(pref):
                tag = tag[len(pref):]
                break

        ladder = list(LADDER)
        if args.include_exploratory and i == 0:
            ladder += EXPLORATORY

        for label, seq, note in ladder:
            name = f"lookback_{tag}_{label}"
            changes = {"seq_length": seq}
            if args.test_end_date:
                changes["test_end_date"] = args.test_end_date
                changes["validation_end_date"] = args.test_end_date
            if args.batch_size_long and seq >= 730:
                changes["batch_size"] = args.batch_size_long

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

            planned.append((name, seq, note, cfg, sorted(moved)))
            rows.append((f"{args.out_dir}/{name}.yml", args.weight_decay))

    base0 = yaml.safe_load((repo / args.backbones[0]).read_text())
    print(f"backbones     : {len(args.backbones)}")
    print(f"baseline      : seq_length {base0['seq_length']} "
          f"(existing run, not regenerated)")
    print(f"test window   : {base0['test_start_date']} - "
          f"{args.test_end_date or base0['test_end_date']}"
          f"{'  [EXTENDED]' if args.test_end_date else '  [inherited]'}")
    print(f"epochs / loss : {base0['epochs']} / {base0['loss']}")
    print()

    test_start = str(base0["test_start_date"])
    end = args.test_end_date or str(base0["test_end_date"])
    try:
        y0 = int(test_start.split("/")[-1])
        y1 = int(end.split("/")[-1])
        span_days = (y1 - y0) * 365
    except Exception:  # noqa: BLE001
        span_days = None

    for name, seq, note, _, moved in planned:
        frac = ""
        if span_days:
            usable = max(span_days - seq, 0)
            frac = f"  usable test ~{usable/365:.1f} y of {span_days/365:.0f} y"
        print(f"  {name:40s} seq={seq:5d}  {note}{frac}")

    if args.dry_run:
        print("\n-- dry run, nothing written")
        return

    out_dir = repo / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, _, _, cfg, _ in planned:
        with open(out_dir / f"{name}.yml", "w") as fh:
            _ryaml.dump(cfg, fh)

    man = repo / args.manifest
    man.write_text("\n".join(f"{c} {w}" for c, w in rows) + "\n")
    print(f"\nwrote {len(planned)} configs to {args.out_dir}/")
    print(f"wrote {man.relative_to(repo)} ({len(rows)} lines)")
    print(f"\nsubmit:  MANIFEST={args.manifest} "
          f"sbatch --array=1-{len(rows)}%2 slurm/bench_array.slurm")


if __name__ == "__main__":
    main()
