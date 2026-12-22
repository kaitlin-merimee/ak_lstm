#!/usr/bin/env python
"""check_state.py -- what is trained, evaluated and scored? READ-ONLY except for results/state/.

Disk is the ground truth (sacct ages out). For every line of configs/donor_v4/train_manifest.txt, plus the
c3 bases, joint runs and Alaska-only runs, reports:
  trained    last epoch checkpoint exists (epochs read from the config)
  evaluated  test/model_epochNNN/test_results.p exists for that epoch
  scored     the run name appears in a per_gauge.csv under results/eval_*
and lists what to do next. Run from the ak_lstm root on a compute node:
  python src/check_state.py
"""
import glob
import inspect
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

MAN = Path("configs/donor_v4/train_manifest.txt")
JOB = "2228345"
# array tasks the paper needs (handoff v31-v32): all fcast s42; the pools released for s43/s44; full-input S0 x3
NEED = set(range(1, 30)) | set(range(59, 68)) | {84, 85, 86, 87} | set(range(117, 126)) | {142, 143, 144, 145} | {30, 88, 146}


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # no slurm here, or a timeout
        return f"({e})"


def last_epoch(d):
    e = [int(m.group(1)) for f in glob.glob(f"{d}/model_epoch*.pt") if (m := re.search(r"epoch(\d+)\.pt$", f))]
    return max(e, default=0)


def expand(spec):
    out = set()
    for part in re.sub(r"%\d+", "", spec).split(","):
        a, _, b = part.partition("-")
        if a.isdigit():
            out |= set(range(int(a), int(b or a) + 1))
    return out


def queue():
    """{task: state}, or None if the scheduler did not answer (then nothing is offered for resubmission)."""
    st, txt = {}, sh("squeue -M granite -u $USER -o '%i|%t|%r'")
    if "CLUSTER" not in txt:
        return None
    for ln in txt.splitlines():
        p = ln.split("|")
        if len(p) != 3 or not p[0].startswith(JOB + "_"):
            continue
        for k in expand(p[0].split("_")[1].strip("[]")):
            st[k] = "running" if p[1] == "R" else ("HELD" if "Held" in p[2] else "pending")
    return st


def scored_runs():
    names = {}
    for f in glob.glob("results/eval_*/**/per_gauge.csv", recursive=True):
        try:
            for r in pd.read_csv(f, usecols=["run"]).run.astype(str).unique():
                names[r] = f
        except ValueError:
            print(f"  note: no 'run' column in {f}")
    return names


def status(exp, epochs, scored):
    dirs = [d for d in glob.glob(f"runs/{exp}_*") if re.fullmatch(re.escape(exp) + r"_\d{4}_\d{6}", Path(d).name)]
    if not dirs:
        return dict(run="", epoch=0, trained=False, evaluated=False, scored=False, n_dirs=0)
    d = max(dirs, key=lambda x: (last_epoch(x), os.path.getmtime(x)))
    n, e = Path(d).name, last_epoch(d)
    return dict(run=n, epoch=e, trained=e >= epochs, n_dirs=len(dirs),
                evaluated=os.path.exists(f"{d}/test/model_epoch{epochs:03d}/test_results.p"), scored=n in scored)


def main():
    if not Path("runs").is_dir():
        raise SystemExit("run this from the ak_lstm root")
    print(f"== ak_lstm state, {datetime.now():%Y-%m-%d %H:%M}")
    try:
        from neuralhydrology.datasetzoo.caravan import load_caravan_timeseries as f
        ft = inspect.signature(f).parameters["filetype"].default
        print(f"NeuralHydrology Caravan reader default: {ft}", "" if ft == "csv" else
              "  <-- STOP: it must be csv. The Oct 2026 area and forcing fixes are only in the CSVs.")
    except ImportError:
        print("NeuralHydrology not importable: use the neuralhydrology env python")

    q, sc, rows = queue(), scored_runs(), []
    q_ok, q = q is not None, q or {}
    if not q_ok:
        print("WARNING: no answer from squeue on granite; the queue column is empty and nothing is suggested for resubmission")
    if MAN.exists():
        for i, ln in enumerate(MAN.read_text().splitlines(), 1):
            if ln.strip():
                c = yaml.safe_load(open(ln.split()[0]))
                rows.append(dict(group="donor", task=i, need=i in NEED, queue=q.get(i, ""), exp=c["experiment_name"],
                                 epochs=c["epochs"], **status(c["experiment_name"], c["epochs"], sc)))
    else:
        print(f"missing {MAN}")
    for g, pat in [("joint", "configs/joint_v4/*.yml"), ("akonly", "configs/akonly_v4/*.yml"), ("c3 base", "configs/c3/*/*.yml")]:
        for f in sorted(glob.glob(pat)):
            c = yaml.safe_load(open(f))
            rows.append(dict(group=g, task=None, need=True, queue="", exp=c["experiment_name"], epochs=c["epochs"],
                             **status(c["experiment_name"], c["epochs"], sc)))
    t = pd.DataFrame(rows)
    if t.empty:
        raise SystemExit("no configs found")
    out = Path("results/state"); out.mkdir(parents=True, exist_ok=True)
    f = out / f"state_{datetime.now():%Y%m%d_%H%M}.csv"
    t.to_csv(f, index=False)

    print("\n== counts (needed for the paper)")
    print(t[t.need].groupby("group")[["trained", "evaluated", "scored"]].sum().assign(total=t[t.need].groupby("group").size()).to_string())
    n = t[t.need]

    def show(title, m):
        x = n[m]
        print(f"\n== {title}: {len(x)}")
        if len(x):
            print(x[["group", "task", "queue", "epoch", "epochs", "exp"]].to_string(index=False))
    show("NOT TRAINED", ~n.trained)
    show("trained, NOT EVALUATED", n.trained & ~n.evaluated)
    show("evaluated, NOT SCORED (or scored under a merged name: joint and akonly folds are)", n.evaluated & ~n.scored)
    held = sorted(int(x) for x in n[(n.queue == "HELD") & ~n.trained].task.dropna())
    if held:
        print("\nHELD but needed. Release with:\n  scontrol -M granite release " + ",".join(f"{JOB}_{k}" for k in held))
    lost = n[(n.group == "donor") & ~n.trained & (n.queue == "")]
    if len(lost) and q_ok:
        print("\nNeeded, not trained and not in the queue (failed or timed out). Resubmit with:\n  sbatch -M granite "
              f"--export=ALL,MANIFEST={MAN} --array={','.join(str(int(k)) for k in lost.task)} slurm/donor_v4_array.slurm")

    print("\n== fine-tune folds with results, by base run and scheme")
    c = {}
    for d in glob.glob("runs/finetune_*"):
        m = re.match(r"finetune_(.+?_\d{4}_\d{6})_(t\d_[a-z]+)_(loo|spatial5|alleligible)", Path(d).name)
        if m:
            c.setdefault(m.groups(), [0, 0])
            c[m.groups()][0] += 1
            c[m.groups()][1] += bool(glob.glob(d + "/test/*/test_results.p"))
    for k, v in sorted(c.items()):
        print(f"  {k[0]:55s} {k[1]:9s} {k[2]:12s} dirs {v[0]:3d}  with results {v[1]:3d}")
    print("\n== all my jobs");  print(sh("squeue -M granite,notchpeak -u $USER -o '%.18i %.10P %.12j %.2t %.10M %R'"))
    print("\n== git"); print(sh("git status --short | wc -l"), "changed or untracked;", sh("git log -1 --format='last commit %h %ad %s'"))
    print("== disk"); print(sh("df -h . | tail -1"))
    print(f"\nwrote {f}")


if __name__ == "__main__":
    main()
