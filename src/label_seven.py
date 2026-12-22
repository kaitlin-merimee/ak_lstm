#!/usr/bin/env python
"""
label_seven.py -- assign regime labels to evaluation gauges that neither
Curran & Biles (2021) nor the hydrograph procedure could label.

Uses regime_classifier.py's own feature builder and fit function, forcing-only
(balanced accuracy 0.753 on AK in the Sept 6-7 run). Trained on DONOR labels
only, so no Alaska label enters training.

Before trusting the seven, it predicts the already-labelled AK gauges and
reports balanced accuracy. If that is far from ~0.75, the rebuild is wrong
(path or id mismatch) and the seven's labels should not be used.

    python src/label_seven.py \
      --donor-labels data/qc/donor_regime_labels.csv \
      --donor-subset data/basin_lists/v3b/donors_train_v3b.txt \
      --ak-labels data/qc/akmaritime_regime_labels.csv \
      --forcing-dir /uufs/.../caravan_unified/timeseries/csv \
      --cache data/qc/regime_forcing_features_v3b.parquet \
      --out data/qc/regime_labels_classifier.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import regime_classifier as rc  # noqa: E402

SEVEN = ["15008000", "15057596", "15129120", "15209700",
         "15226620", "15291700", "15293700"]

ap = argparse.ArgumentParser()
ap.add_argument("--donor-labels", required=True)
ap.add_argument("--donor-subset", default=None, help="optional list restricting donors (e.g. v3b pool)")
ap.add_argument("--ak-labels", default=None, help="labelled AK gauges, used only to validate the rebuild")
ap.add_argument("--forcing-dir", required=True)
ap.add_argument("--cache", required=True, help="read if it exists, else built and written here")
ap.add_argument("--prefix", default="akmaritime_")
ap.add_argument("--out", required=True)
a = ap.parse_args()

donors = pd.read_csv(a.donor_labels, dtype={rc.BASIN_COL: str}).set_index(rc.BASIN_COL)[rc.LABEL_COL]
if a.donor_subset:
    keep = {l.strip() for l in open(a.donor_subset) if l.strip()}
    donors = donors[donors.index.isin(keep)]
print(f"donor labels: {len(donors)}   counts: {donors.value_counts().to_dict()}")

ak = None
if a.ak_labels:
    ak = pd.read_csv(a.ak_labels, dtype={rc.BASIN_COL: str}).set_index(rc.BASIN_COL)[rc.LABEL_COL]
    ak = ak[~ak.index.isin([a.prefix + s for s in SEVEN])]

ids = [a.prefix + s for s in SEVEN]
need = donors.index.union(pd.Index(ids))
if ak is not None:
    need = need.union(ak.index)

cache = Path(a.cache)
F = pd.read_parquet(cache) if cache.exists() else pd.DataFrame()
todo = [b for b in need if b not in F.index]
if todo:
    print(f"building forcing features for {len(todo)} basins (cached to {cache})")
    F = pd.concat([F, rc.build_features(pd.Index(todo), Path(a.forcing_dir))])
    if "_error" in F:
        F = F.drop(columns="_error")
    cache.parent.mkdir(parents=True, exist_ok=True)
    F.to_parquet(cache)

good = F.dropna(thresh=int(0.8 * F.shape[1])).index
bad7 = [b for b in ids if b not in good]
if bad7:
    sys.exit(f"missing features for {bad7} -- check --prefix and --forcing-dir")

tr = donors.index.intersection(good)
classes = sorted(set(donors))
print(f"training donors with features: {len(tr)}   classes: {classes}")

# validate the rebuild on labelled AK gauges before trusting the seven
if ak is not None:
    te = ak.index.intersection(good)
    _, pv, _ = rc.fit_eval(F.loc[tr], donors.loc[tr], F.loc[te], ak.loc[te], "forcing_only", classes)
    ba = balanced_accuracy_score(ak.loc[te], pv)
    print(f"\nVALIDATION on {len(te)} labelled AK gauges: balanced accuracy {ba:.3f} (Sept run: 0.753)")
    if abs(ba - 0.753) > 0.10:
        print("WARNING: far from the September result -- inspect before using the seven's labels")

dummy = pd.Series(classes[0], index=ids)
clf, pred, _ = rc.fit_eval(F.loc[tr], donors.loc[tr], F.loc[ids], dummy, "forcing_only", classes)

out = pd.DataFrame({"basin": ids, "usgs_site_no": SEVEN, "regime": pred,
                    "regime_source": "classifier_forcing_only"})
if hasattr(clf, "predict_proba"):
    try:
        P = clf.predict_proba(F.loc[ids].fillna(F.loc[tr].median()))
        for i, c in enumerate(clf.classes_):
            out[f"p_{c}"] = np.round(P[:, i], 3)
        out["p_max"] = P.max(axis=1).round(3)
    except Exception as e:
        print(f"(no probabilities: {e})")

Path(a.out).parent.mkdir(parents=True, exist_ok=True)
out.to_csv(a.out, index=False)
print("\n" + out.to_string(index=False))
print(f"\nwrote {a.out}")
