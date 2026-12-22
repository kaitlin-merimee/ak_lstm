#!/usr/bin/env python
"""make_akonly_v4.py -- Alaska-only models: the S0 recipe with NO donor basins.

Question: what does pre-training on global donors add over training on Alaska alone?
Bases are the S0_global_all donor configs, so architecture, inputs, loss, learning-rate schedule and seed match the
global model they are compared with. Basin lists are the ones the sequential fine-tunes used (configs/folds_v4), so
every held-out gauge is held out here too. The only keys changed are the three basin files, experiment_name,
(sensitivity arm only) epochs, and static_attributes: an attribute that is identical at every training gauge of ANY fold
(cropland: there is none in maritime Alaska) carries no information, and NeuralHydrology refuses to normalise it. It is
dropped from ALL Alaska-only runs, so every fold has the same inputs. Anything else stops the script.

validation = the training gauges (monitoring only, same rule as the fine-tunes). The held-out fold is never used for
validation; the August akonly_sp5 configs did that, so do not use those.

  python src/make_akonly_v4.py            # dry run
  python src/make_akonly_v4.py --write    # configs/akonly_v4/*.yml + manifest.txt ("config wd", donor_v4_array format)
Default = spatial5 x {forecastable, full inputs} x seeds 42-44 = 30 runs, plus 5 longer runs (100 epochs, forecastable,
s42) to show the result is not just undertraining: about 60 basins give ~150x fewer updates per epoch than the pool.
"""
import argparse
import re
from pathlib import Path

import pandas as pd
import yaml

ALLOWED = {"static_attributes", "train_basin_file", "validation_basin_file", "test_basin_file", "experiment_name", "epochs"}


def ids(p):
    return [x.strip() for x in Path(p).read_text().splitlines() if x.strip()]


def folds(scheme, root, only):
    d = Path(root) / scheme
    out = {}
    for tr in sorted(d.glob("train_*.txt")):
        k = tr.stem[6:]
        te = d / f"test_{k}.txt"
        if not te.exists():
            raise SystemExit(f"no test list for {tr}")
        if only and k not in only:
            continue
        a, b = ids(tr), ids(te)
        if set(a) & set(b):
            raise SystemExit(f"LEAK: {sorted(set(a) & set(b))[:5]} in both {tr} and {te}")
        bad = [x for x in a + b if not x.startswith("akmaritime_")]
        if bad:
            raise SystemExit(f"non-Alaska basins in {tr}/{te}: {bad[:5]}")
        if len(set(a)) != len(a):
            raise SystemExit(f"duplicate basins in {tr}")
        out[k] = (tr, te, len(a), len(b))
    if not out:
        raise SystemExit(f"no folds in {d}")
    return out


def constant_attributes(base, F):
    """Static attributes with zero or undefined spread over the training gauges of any fold, as NeuralHydrology sees them."""
    d = Path(base["data_dir"]) / "attributes" / "akmaritime"
    fs = sorted(d.glob("*.csv"))
    if not fs:
        raise SystemExit(f"no attribute tables in {d}")
    T = pd.concat([pd.read_csv(f).drop_duplicates("gauge_id").set_index("gauge_id") for f in fs], axis=1)
    T = T.loc[:, ~T.columns.duplicated()]
    need = list(base["static_attributes"]); miss = [c for c in need if c not in T]
    if miss:
        raise SystemExit(f"static attributes not in {d}: {miss}")
    bad = {}
    for k, (tr, te, _, _) in F.items():
        x = T.reindex(ids(tr))[need].apply(pd.to_numeric, errors="coerce")
        gone = x.isna().any(axis=1)
        if gone.any():
            raise SystemExit(f"fold {k}: static attributes missing for {x.index[gone].tolist()[:8]}")
        s = x.std()
        for c in s[~(s > 0)].index:
            bad.setdefault(c, []).append(k)
        near = [c for c in need if c not in bad and (x[c] != x[c].mode()[0]).sum() <= 2]
        if near:
            print(f"fold {k}: note, differs at only 1-2 training gauges: {near}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bases", default="configs/donor_v4/{tag}/strat_S0_global_all.yml")
    ap.add_argument("--inputs", nargs="+", default=["fcast", "full"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--scheme", choices=["spatial5", "loo"], default="spatial5")
    ap.add_argument("--only", nargs="*", help="fold keys to keep, e.g. the scored gauges for loo")
    ap.add_argument("--folds-root", default="configs/folds_v4")
    ap.add_argument("--long-epochs", type=int, default=100, help="0 = no sensitivity arm")
    ap.add_argument("--wd", default="1e-5")
    ap.add_argument("--out", default="configs/akonly_v4")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    F = folds(a.scheme, a.folds_root, a.only)
    for k, (tr, te, n, m) in F.items():
        print(f"fold {k}: train {n}, held out {m}")
    short = {"spatial5": "sp5", "loo": "loo"}[a.scheme]
    jobs = [(i, s, None) for i in a.inputs for s in a.seeds]
    if a.long_epochs and a.scheme == "spatial5":
        jobs.append((a.inputs[0], a.seeds[0], a.long_epochs))
    out, lines, drop = Path(a.out), [], {}
    for inp, seed, ep in jobs:
        bp = Path(a.bases.format(tag=f"{inp}_s{seed}"))
        if not bp.exists():
            raise SystemExit(f"base config not found: {bp}")
        base = yaml.safe_load(bp.read_text())
        # PyYAML reads 5e-05 as text and writes it back quoted; stock NeuralHydrology then fails when it reaches that
        # epoch. Same values, written as numbers.
        lr = base["learning_rate"]
        base["learning_rate"] = {int(k): float(v) for k, v in lr.items()} if isinstance(lr, dict) else float(lr)
        if base.get("seed") != seed:
            raise SystemExit(f"{bp}: seed is {base.get('seed')}, expected {seed}")
        if str(base.get("loss")).upper().find("NSE") < 0:
            raise SystemExit(f"{bp}: loss is {base.get('loss')}, expected the NSE loss")
        drop[inp] = drop.get(inp) or constant_attributes(base, F)
        if drop[inp]:
            print(f"{inp}: dropped as constant {drop[inp]} (attribute: folds)")
        keep = [x for x in base["static_attributes"] if x not in drop[inp]]
        for k, (tr, te, _, _) in F.items():
            c = dict(base); c["static_attributes"] = keep
            c.update(train_basin_file=str(tr), validation_basin_file=str(tr), test_basin_file=str(te),
                     experiment_name=f"akonly_v4_{inp}_s{seed}{f'_e{ep}' if ep else ''}_{short}_{k}")
            if ep:
                c["epochs"] = ep
            diff = {x for x in set(base) | set(c) if base.get(x) != c.get(x)}
            if diff - ALLOWED:
                raise SystemExit(f"contract violation: {diff - ALLOWED}")
            if not re.fullmatch(r"[A-Za-z0-9_]+", c["experiment_name"]):
                raise SystemExit(f"bad name {c['experiment_name']}")
            f = out / f"{c['experiment_name']}.yml"
            lines.append(f"{f} {a.wd}")
            if a.write:
                out.mkdir(parents=True, exist_ok=True)
                f.write_text(yaml.safe_dump(c, sort_keys=False))
        print(f"{inp} s{seed}: {len(F)} runs, epochs {ep or base['epochs']}, lr {base.get('learning_rate')}")
    man = out / ("manifest.txt" if a.scheme == "spatial5" else f"manifest_{a.scheme}.txt")
    if a.write:
        for ln in lines:  # read back what was written
            v = yaml.safe_load(open(ln.split()[0]))["learning_rate"]
            if not all(isinstance(x, float) for x in (v.values() if isinstance(v, dict) else [v])):
                raise SystemExit(f"{ln}: learning rate is not numeric after writing: {v}")
        man.write_text("\n".join(lines) + "\n")
        print(f"\nwrote {len(lines)} configs and {man}")
    else:
        print(f"\nDRY RUN: {len(lines)} configs, nothing written")


if __name__ == "__main__":
    main()
