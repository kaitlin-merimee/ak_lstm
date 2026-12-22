#!/usr/bin/env python
"""
make_fwd_runs.py -- build forward-run dirs for the 2026 field plot.

Clones the recipe of the forward run that already works (runs/fwd2026_lb730):
test_start_date, test_end_date, data_dir and device are READ FROM ITS config.yml,
and the basin ids are taken from its test_basin_file, so nothing here is re-typed.

Creates (skips any that exist, unless --force):
    runs/fwd2026_temporal_nse_v3/     <- newest runs/temporal_nse_v3_*      (7 ADCP basins)
    runs/fwd2026_ftloo_<site>/        <- runs/finetune_statics_embed_loo_<site>_*
                                         (1 basin each: the fold that HELD OUT that gauge)
Each gets: highest-epoch checkpoint (copied), train_data/ (scaler), and a config.yml
that is the source config with only these top-level keys changed:
    experiment_name, run_dir, train_dir, img_log_dir, test_basin_file,
    test_start_date, test_end_date, data_dir, device
Config edits are text-level (no YAML round trip), so every other line is byte-identical.

Also writes:
    data/basin_lists/field2026/adcp_sites.txt, adcp_<site>.txt
    configs/fwd2026_manifest.txt      one run dir per line
    slurm/fwd2026_array.slurm         CPU array over the manifest; skips finished dirs

    python src/make_fwd_runs.py                 # from the repo root
    sbatch --array=1-N slurm/fwd2026_array.slurm   # N is printed at the end
"""
import argparse
import glob
import os
import re
import shutil
import sys

REPO_DEFAULT = "/uufs/chpc.utah.edu/common/home/johnsonrc-group2/Meyer/ak_lstm"
CLONE_KEYS = ["test_start_date", "test_end_date", "data_dir", "device"]
DROP_KEYS = ["per_basin_test_periods_file"]  # would override the cloned test window


def read_key(lines, key):
    for l in lines:
        m = re.match(rf"^{re.escape(key)}:\s*(.*?)\s*$", l)
        if m:
            return m.group(1).strip("'\"")
    return None


def set_key(lines, key, value):
    """Replace a top-level key (and any indented / '- ' continuation lines); append if absent.
    value=None deletes the key."""
    out, i, done = [], 0, False
    while i < len(lines):
        if re.match(rf"^{re.escape(key)}:", lines[i]):
            i += 1
            while i < len(lines) and re.match(r"^(\s+\S|- )", lines[i]):
                i += 1
            if value is not None:
                out.append(f"{key}: {value}\n")
            done = True
            continue
        out.append(lines[i])
        i += 1
    if not done and value is not None:
        if out and not out[-1].endswith("\n"):
            out[-1] += "\n"
        out.append(f"{key}: {value}\n")
    return out


def newest(pattern, exclude="fwd2026"):
    hits = [d for d in glob.glob(pattern) if os.path.isdir(d) and exclude not in os.path.basename(d)]
    return max(hits, key=os.path.getmtime) if hits else None, hits


def top_checkpoint(run_dir):
    pts = glob.glob(os.path.join(run_dir, "model_epoch*.pt"))
    return max(pts, key=lambda p: int(re.search(r"model_epoch(\d+)", p).group(1))) if pts else None


def build(repo, src, dst_name, basin_file_rel, recipe, force):
    dst = os.path.join(repo, "runs", dst_name)
    if os.path.exists(dst):
        if not force:
            print(f"  [exists] runs/{dst_name}  (use --force to rebuild)")
            return dst
        shutil.rmtree(dst)
    ck = top_checkpoint(src)
    if ck is None:
        print(f"  [SKIP] no model_epoch*.pt in {src}")
        return None
    cfg_src = os.path.join(src, "config.yml")
    lines = open(cfg_src).readlines()

    td, note = os.path.join(src, "train_data"), None
    if not os.path.isdir(td):  # fine-tune dir without its own scaler -> take the base run's
        base = read_key(lines, "base_run_dir")
        if base and not os.path.isabs(base):
            base = os.path.join(repo, base)
        td = os.path.join(base, "train_data") if base else None
        if not td or not os.path.isdir(td):
            print(f"  [SKIP] no train_data/ in {src} or its base_run_dir")
            return None
        note = f"      scaler taken from base run: {os.path.relpath(td, repo)}"

    os.makedirs(dst)
    shutil.copy2(ck, dst)
    shutil.copytree(td, os.path.join(dst, "train_data"))

    for k in CLONE_KEYS:
        lines = set_key(lines, k, recipe[k])
    for k in DROP_KEYS:
        lines = set_key(lines, k, None)
    lines = set_key(lines, "test_basin_file", basin_file_rel)
    lines = set_key(lines, "experiment_name", dst_name)
    lines = set_key(lines, "run_dir", dst)
    if read_key(lines, "train_dir") is not None:
        lines = set_key(lines, "train_dir", os.path.join(dst, "train_data"))
    if read_key(lines, "img_log_dir") is not None:
        lines = set_key(lines, "img_log_dir", os.path.join(dst, "img_log"))
    with open(os.path.join(dst, "config.yml"), "w") as f:
        f.writelines(lines)
    print(f"  [built] runs/{dst_name}  <- {os.path.basename(src)} / {os.path.basename(ck)}")
    if note:
        print(note)
    return dst


SLURM = """#!/bin/bash
#SBATCH --job-name=fwd2026
#SBATCH --account=notchpeak-shared-short
#SBATCH --partition=notchpeak-shared-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/logs/%x_%A_%a.out
# If the header that ran fwd2026_lb730 (job 15632991) differs, use that one.
set -euo pipefail
module purge
module load miniconda3/25.9.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate neuralhydrology

cd {repo}
RUN_DIR=$(sed -n "${{SLURM_ARRAY_TASK_ID}}p" configs/fwd2026_manifest.txt)
echo "task ${{SLURM_ARRAY_TASK_ID}} -> ${{RUN_DIR}}"
if compgen -G "${{RUN_DIR}}/test/model_epoch*/test_results.p" > /dev/null; then
    echo "already evaluated, skipping"; exit 0
fi
nh-run evaluate --run-dir "${{RUN_DIR}}" --gpu -1
ls -l "${{RUN_DIR}}"/test/model_epoch*/test_results.p
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=REPO_DEFAULT if os.path.isdir(REPO_DEFAULT) else os.getcwd())
    ap.add_argument("--adcp", default=None, help="default <repo>/data/field/adcp_usgs_flows.csv")
    ap.add_argument("--recipe", default="runs/fwd2026_lb730", help="forward run whose config is cloned")
    ap.add_argument("--ceiling-src", default=None, help="default: newest runs/temporal_nse_v3_*")
    ap.add_argument("--ft-stem", default="finetune_statics_embed_loo_{bid}")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    repo = os.path.abspath(a.repo)
    rel = lambda p: os.path.relpath(p, repo)

    # ---- sites
    import csv
    adcp = a.adcp or os.path.join(repo, "data", "field", "adcp_usgs_flows.csv")
    sites = [r["usgs_site_no"].zfill(8) for r in csv.DictReader(open(adcp))]
    print(f"ADCP sites ({len(sites)}): {' '.join(sites)}")

    # ---- recipe
    rdir = a.recipe if os.path.isabs(a.recipe) else os.path.join(repo, a.recipe)
    rlines = open(os.path.join(rdir, "config.yml")).readlines()
    recipe = {k: read_key(rlines, k) for k in CLONE_KEYS}
    missing = [k for k, v in recipe.items() if v is None]
    if missing:
        sys.exit(f"recipe config lacks {missing}")
    print(f"recipe from {rel(rdir)}:")
    for k, v in recipe.items():
        print(f"    {k}: {v}")
    tbf = read_key(rlines, "test_basin_file")
    tbf = tbf if os.path.isabs(tbf) else os.path.join(repo, tbf)
    recipe_basins = [l.strip() for l in open(tbf) if l.strip()]
    ids = {}
    for s in sites:
        hit = [b for b in recipe_basins if b.endswith(s)]
        if hit:
            ids[s] = hit[0]
        else:
            print(f"  [warn] {s} not in {rel(tbf)} -- it was not in the lb730 forward run either; skipped")

    # ---- basin lists
    bl = os.path.join(repo, "data", "basin_lists", "field2026")
    os.makedirs(bl, exist_ok=True)
    all_file = os.path.join(bl, "adcp_sites.txt")
    with open(all_file, "w") as f:
        f.write("".join(f"{b}\n" for b in ids.values()))
    for s, b in ids.items():
        with open(os.path.join(bl, f"adcp_{s}.txt"), "w") as f:
            f.write(b + "\n")

    built = []
    # ---- temporal ceiling
    print("\ntemporal ceiling")
    src = a.ceiling_src
    if src is None:
        src, hits = newest(os.path.join(repo, "runs", "temporal_nse_v3_*"))
        if len(hits) > 1:
            print(f"  {len(hits)} candidates, using newest: {os.path.basename(src)}")
    elif not os.path.isabs(src):
        src = os.path.join(repo, src)
    if src and os.path.isdir(src):
        d = build(repo, src, "fwd2026_temporal_nse_v3", rel(all_file), recipe, a.force)
        if d:
            built.append(d)
    else:
        print("  [SKIP] no runs/temporal_nse_v3_* found; pass --ceiling-src")

    # ---- LOO fine-tunes: the fold that held out each gauge
    print("\nfine-tuned, leave-one-out")
    for s, b in ids.items():
        src, hits = newest(os.path.join(repo, "runs", a.ft_stem.format(bid=s) + "_*"))
        if src is None:
            print(f"  [none] {s}: no {a.ft_stem.format(bid=s)}_* -> no fine-tuned line at this site")
            continue
        if len(hits) > 1:
            print(f"  {s}: {len(hits)} fold dirs, using newest")
        # guard: the held-out gauge must not be in the fold's train list
        tl = read_key(open(os.path.join(src, "config.yml")).readlines(), "train_basin_file")
        if tl:
            tl = tl if os.path.isabs(tl) else os.path.join(repo, tl)
            if os.path.exists(tl) and b in {l.strip() for l in open(tl)}:
                print(f"  [SKIP] {s}: {b} IS in this fold's train list -- not a held-out model")
                continue
        d = build(repo, src, f"fwd2026_ftloo_{s}", rel(os.path.join(bl, f"adcp_{s}.txt")), recipe, a.force)
        if d:
            built.append(d)

    # ---- manifest + slurm
    os.makedirs(os.path.join(repo, "configs"), exist_ok=True)
    os.makedirs(os.path.join(repo, "slurm", "logs"), exist_ok=True)
    with open(os.path.join(repo, "configs", "fwd2026_manifest.txt"), "w") as f:
        f.write("".join(f"{rel(d)}\n" for d in built))
    with open(os.path.join(repo, "slurm", "fwd2026_array.slurm"), "w") as f:
        f.write(SLURM.format(repo=repo))
    n = len(built)
    print(f"\n{n} run dirs in configs/fwd2026_manifest.txt")
    if n:
        print(f"check one config first:\n    diff {rel(os.path.join(rdir, 'config.yml'))} {rel(built[0])}/config.yml | head -40")
        print(f"then, from a notchpeak node:\n    sbatch --array=1-{n} slurm/fwd2026_array.slurm")


if __name__ == "__main__":
    main()
