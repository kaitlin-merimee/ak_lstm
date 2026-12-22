#!/usr/bin/env python
"""patch_transform_configs.py -- point abl_c3_logq / abl_c3_sqrtq at the transformed targets.

For each config:
  * removes the invalid custom_normalization entry for streamflow (NH only accepts
    centering/scaling, which is why these runs failed)
  * target_variables: [streamflow]  ->  [streamflow_log] / [streamflow_sqrt]
  * additional_feature_files: [<pickle>]  (refuses if the key is already set)
  * drops streamflow from clip_targets_to_zero (a log target is negative below 1 mm/d)
  * prints every other line that still mentions 'streamflow' for you to review
Writes a .bak next to each config, then the patched file in place.
Everything else (loss, sizes, lists, periods, experiment_name) is untouched, so
the runs differ from the h1024 backbone in the target only.

Usage:
  python src/patch_transform_configs.py --meta data/transformed_targets/transformed_targets_c3.json \\
      --logq configs/c3/ablation/abl_c3_logq.yml --sqrtq configs/c3/ablation/abl_c3_sqrtq.yml
"""
import argparse
import json
import shutil
import sys

try:
    from ruamel.yaml import YAML
    _y = YAML(); _y.preserve_quotes = True
    load = lambda p: _y.load(open(p))
    dump = lambda d, p: _y.dump(d, open(p, "w"))
except ImportError:
    import yaml
    load = lambda p: yaml.safe_load(open(p))
    dump = lambda d, p: yaml.safe_dump(dict(d), open(p, "w"), sort_keys=False)


def patch(path, kind, pickle_path, var="streamflow"):
    c = load(path)
    tv = list(c.get("target_variables") or [])
    if tv == [f"{var}_{kind}"] and pickle_path in list(c.get("additional_feature_files") or []):
        print(f"{path}: already patched, skipping"); return
    if tv != [var]:
        sys.exit(f"{path}: expected target_variables [{var}], found {tv}")
    changes = []
    cn = c.get("custom_normalization")
    if cn and var in cn:
        changes.append(f"removed custom_normalization.{var} = {dict(cn[var])}")
        del cn[var]
        if not cn:
            del c["custom_normalization"]
    c["target_variables"] = [f"{var}_{kind}"]
    changes.append(f"target_variables -> [{var}_{kind}]")
    if c.get("additional_feature_files"):
        sys.exit(f"{path}: additional_feature_files already set ({c['additional_feature_files']}); merge by hand")
    c["additional_feature_files"] = [pickle_path]
    changes.append(f"additional_feature_files -> [{pickle_path}]")
    ctz = c.get("clip_targets_to_zero")
    if ctz and var in list(ctz):
        c["clip_targets_to_zero"] = [v for v in ctz if v != var]
        if not c["clip_targets_to_zero"]:
            del c["clip_targets_to_zero"]
        changes.append(f"removed {var} from clip_targets_to_zero")
    for k, v in c.items():
        if k not in ("target_variables", "additional_feature_files") and var in str(v):
            print(f"  REVIEW {k}: {v}")
    shutil.copy(path, path + ".bak")
    dump(c, path)
    print(f"{path}:\n  " + "\n  ".join(changes))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--logq", required=True)
    ap.add_argument("--sqrtq", required=True)
    a = ap.parse_args()
    m = json.load(open(a.meta))
    patch(a.logq, "log", m["files"]["log"], m["var"])
    patch(a.sqrtq, "sqrt", m["files"]["sqrt"], m["var"])


if __name__ == "__main__":
    main()
