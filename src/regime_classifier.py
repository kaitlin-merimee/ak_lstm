"""
Regime classifier: HydroATLAS statics + forcing-climatology timing features.

Train on donor basins (hydrograph-derived regime labels), evaluate on labelled
maritime-AK gauges. Fits two models with identical settings so the statics-only
vs statics+forcing comparison isolates the feature contribution:

    python src/regime_classifier.py \
        --donor-labels data/qc/donor_regime_labels.csv \
        --ak-labels    data/qc/akmaritime_regime_labels.csv \
        --statics      data/attributes/hydroatlas.csv \
        --forcing-dir  data/forcing \
        --out          figures/tables/regime_classifier

Everything in FILL-IN blocks depends on your file layout and column names.
Every feature is computable at an ungauged site: nothing touches observed flow.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score

# ---------------------------------------------------------------- FILL-IN ---
# Column names in the per-basin forcing files (ERA5-Land as fed to NH).
CLIM_START, CLIM_END = "1981-10-01", "2010-09-30"   # training window only
LABEL_COL = "regime"          # values: rain / snow / melt
BASIN_COL = "basin_id"

COL_P     = "total_precipitation_sum"
COL_TMEAN = "temperature_2m_mean"
COL_TMIN  = "temperature_2m_min"
COL_TMAX  = "temperature_2m_max"
COL_PET   = "potential_evaporation_sum_ERA5_LAND"
COL_SWE   = "snow_depth_water_equivalent_mean"

def load_forcing(basin: str, forcing_dir: Path) -> pd.DataFrame:
    """forcing_dir = <caravan>/timeseries/csv ; NH's subdataset rule."""
    f = forcing_dir / basin.split('_')[0] / f'{basin}.csv'
    d = pd.read_csv(f, parse_dates=['date']).set_index('date')
    return d.loc[CLIM_START:CLIM_END]
# ----------------------------------------------------------------------------


def circ_doy(doys: np.ndarray):
    """Circular mean of day-of-year -> (sin, cos, mean_doy). Avoids the
    Dec/Jan wraparound that a plain mean of DOY would break on."""
    ang = 2 * np.pi * doys / 365.25
    s, c = np.nanmean(np.sin(ang)), np.nanmean(np.cos(ang))
    mean = (np.arctan2(s, c) % (2 * np.pi)) * 365.25 / (2 * np.pi)
    return s, c, mean


def forcing_features(df: pd.DataFrame) -> dict:
    df = df.copy()
    df["wy"] = df.index.year + (df.index.month >= 10)
    P, T = df[COL_P].clip(lower=0), df[COL_TMEAN]
    out = {}

    # --- volume / energy climatology
    out["p_annual"] = P.groupby(df.wy).sum().mean()
    out["t_annual"] = T.mean()
    out["aridity"] = df[COL_PET].clip(lower=0).sum() / max(P.sum(), 1e-6)
    out["frac_days_below0"] = (T < 0).mean()
    out["frac_days_tmax_below0"] = (df[COL_TMAX] < 0).mean()

    # --- snow fraction proxy from forcing, not flow
    out["frac_p_frozen"] = P[T < 0].sum() / max(P.sum(), 1e-6)
    out["frac_p_frozen_tmax"] = P[df[COL_TMAX] < 0].sum() / max(P.sum(), 1e-6)

    # --- Pardé-style monthly coefficients on precipitation (12 features)
    pm = P.groupby(df.index.month).mean()
    parde = pm / pm.mean()
    for m in range(1, 13):
        out[f"parde_p_{m:02d}"] = parde.get(m, np.nan)
    # precipitation seasonality (Walsh–Lawler-style): sum |monthly - annual/12| / annual
    out["p_seasonality"] = (pm - pm.mean()).abs().sum() / max(pm.sum(), 1e-6)

    # --- SWE timing (ERA5-Land SWE is a forcing input, available ungauged)
    if COL_SWE in df:
        swe = df[COL_SWE].clip(lower=0)
        peak_doy, melt_cent, swe_max_ratio = [], [], []
        for wy, g in swe.groupby(df.wy):
            if g.isna().all() or g.max() <= 0:
                continue
            peak_doy.append(g.idxmax().dayofyear)
            d = g.diff()
            loss = (-d).clip(lower=0)
            if loss.sum() > 0:
                melt_cent.append(np.average(g.index.dayofyear, weights=loss.values))
            swe_max_ratio.append(g.max() / max(P[df.wy == wy].sum(), 1e-6))
        s, c, mean = circ_doy(np.array(peak_doy)) if peak_doy else (np.nan,) * 3
        out["swe_peak_doy_sin"], out["swe_peak_doy_cos"], out["swe_peak_doy"] = s, c, mean
        s, c, mean = circ_doy(np.array(melt_cent)) if melt_cent else (np.nan,) * 3
        out["melt_centroid_sin"], out["melt_centroid_cos"], out["melt_centroid_doy"] = s, c, mean
        out["swe_max_over_p"] = np.nanmean(swe_max_ratio) if swe_max_ratio else np.nan
        out["frac_days_snow_on_ground"] = (swe > 1e-3).mean()

    # --- temperature timing: DOY the 30-d mean T first crosses 0 in spring
    t30 = T.rolling(30, center=True).mean()
    cross = []
    for wy, g in t30.groupby(df.wy):
        spring = g[(g.index.month >= 2) & (g.index.month <= 7)]
        pos = spring[spring > 0]
        if len(pos):
            cross.append(pos.index[0].dayofyear)
    s, c, mean = circ_doy(np.array(cross)) if cross else (np.nan,) * 3
    out["t0_cross_doy_sin"], out["t0_cross_doy_cos"], out["t0_cross_doy"] = s, c, mean
    return out


def build_features(basins, forcing_dir: Path) -> pd.DataFrame:
    rows = {}
    for i, b in enumerate(basins):
        try:
            rows[b] = forcing_features(load_forcing(b, forcing_dir))
        except Exception as e:  # keep going; report at the end
            rows[b] = {"_error": str(e)}
        if i % 500 == 0:
            print(f"  {i}/{len(basins)}", flush=True)
    F = pd.DataFrame.from_dict(rows, orient="index")
    if "_error" in F:
        bad = F["_error"].dropna()
        print(f"{len(bad)} basins failed feature build; first few:\n{bad.head()}")
        F = F.drop(columns="_error")
    return F


def fit_eval(Xtr, ytr, Xte, yte, name, classes, seed=0):
    clf = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
        l2_regularization=1.0, early_stopping=True, random_state=seed,
    )
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    cv_acc = cross_val_score(clf, Xtr, ytr, cv=cv, scoring="balanced_accuracy")
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    cm = pd.DataFrame(confusion_matrix(yte, pred, labels=classes),
                      index=[f"true_{c}" for c in classes],
                      columns=[f"pred_{c}" for c in classes])
    print(f"\n=== {name}  ({Xtr.shape[1]} features)")
    print(f"donor 5-fold balanced acc : {cv_acc.mean():.3f} ± {cv_acc.std():.3f}")
    print(f"AK accuracy               : {accuracy_score(yte, pred):.3f}")
    print(f"AK balanced accuracy      : {balanced_accuracy_score(yte, pred):.3f}")
    print("AK per-class recall       :",
          {c: round(cm.loc[f'true_{c}'].iloc[list(classes).index(c)] / max(cm.loc[f'true_{c}'].sum(), 1), 3)
           for c in classes})
    print(cm)
    return clf, pred, cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor-labels", required=True)
    ap.add_argument("--ak-labels", required=True)
    ap.add_argument("--statics", required=True, help="HydroATLAS attributes, one row per basin")
    ap.add_argument("--forcing-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None, help="parquet cache for forcing features")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    donors = pd.read_csv(a.donor_labels, dtype={BASIN_COL: str}).set_index(BASIN_COL)[LABEL_COL]
    ak = pd.read_csv(a.ak_labels, dtype={BASIN_COL: str}).set_index(BASIN_COL)[LABEL_COL]
    statics = pd.read_csv(a.statics, dtype={BASIN_COL: str}).set_index(BASIN_COL)
    statics = statics.select_dtypes("number")
    classes = sorted(set(donors) | set(ak))
    print(f"donors={len(donors)}  AK={len(ak)}  classes={classes}")
    print("AK label counts:", ak.value_counts().to_dict())

    all_basins = donors.index.union(ak.index)
    cache = Path(a.cache) if a.cache else out / "forcing_features.parquet"
    if cache.exists():
        F = pd.read_parquet(cache)
    else:
        print("building forcing features...")
        F = build_features(all_basins, Path(a.forcing_dir))
        F.to_parquet(cache)

    X_stat = statics.reindex(all_basins)
    X_both = X_stat.join(F, how="left")
    keep = X_both.dropna(thresh=int(0.8 * X_both.shape[1])).index
    tr = donors.index.intersection(keep); te = ak.index.intersection(keep)
    print(f"usable: donors={len(tr)}  AK={len(te)}")

    results = {}
    for name, X in [("statics_only", X_stat), ("statics_plus_forcing", X_both),
                    ("forcing_only", F.reindex(all_basins))]:
        clf, pred, cm = fit_eval(X.loc[tr], donors.loc[tr], X.loc[te], ak.loc[te], name, classes)
        cm.to_csv(out / f"confusion_{name}.csv")
        results[name] = pd.Series(pred, index=te)
    preds = pd.DataFrame(results); preds["true"] = ak.loc[te]
    preds.to_csv(out / "ak_predictions.csv")
    print(f"\nwrote {out}/ak_predictions.csv — feed the statics_plus_forcing column into the "
          "§6.2 sensitivity analysis to get the NSE cost of realistic misassignment.")


if __name__ == "__main__":
    main()
