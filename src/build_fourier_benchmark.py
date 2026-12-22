#!/usr/bin/env python
"""build_fourier_benchmark.py -- regionalised seasonal-cycle (Fourier) benchmark,
Common Evaluation Protocol v0.41 section 7.

  1. Each DONOR gauge's average year is fitted on the TRAINING window only
     (WY1982-2010; protocol s3 space-time separation) as
        q(t) = a0 + a1 cos(wt) + b1 sin(wt) + a2 cos(2wt) + b2 sin(2wt),  w = 2*pi/365.25
     in mm/d (same units and area normalisation as the LSTM target).
  2. Coefficients are split into magnitude and shape -- log(a0) and a1/a0, b1/a0,
     a2/a0, b2/a0 -- and regressed on the backbone's static attributes
     (ridge, penalty by efficient LOO-CV inside the donor set; kNN as a check).
  3. Each target gets a curve predicted with the same holdout as the gate:
        loo      : every donor except the target            (Tier 1)
        spatial5 : donors flagged 'train' for that fold      (Tier 1; matches the LSTM,
                   whose validation fold only monitors and never updates weights)
        insample : the gauge's own training-window curve     (Tier 2 upper bound; donors only)
  4. The curve is evaluated on every day of the scoring window (clipped >= 0) and written
     in the common results schema (gauge_id, date, sim) next to observations.parquet, so
     eval_protocol.py scores it as a run and can use it as --reference for dNSE.

Donors: evaluated gauges with >= --min-days observed training-window days covering
>= --min-months calendar months. Short-record gauges are targets, never donors.
"""
import argparse, os, re
import numpy as np
import pandas as pd

W = 2 * np.pi / 365.25
STATICS = ["ele_mt_sav", "slp_dg_sav", "cly_pc_sav", "snd_pc_sav", "slt_pc_sav", "soc_th_sav",
           "kar_pc_sse", "for_pc_sse", "crp_pc_sse", "urb_pc_sse", "lka_pc_sse", "inu_pc_slt",
           "gla_pc_sse", "prm_pc_sse", "snw_pc_syr", "gwt_cm_sav", "pre_mm_syr", "pet_mm_syr",
           "ari_ix_sav", "cmi_ix_syr", "tmp_dc_syr", "run_mm_syr", "swc_pc_syr"]
COEF = ["log_a0", "r1", "s1", "r2", "s2"]
LAMBDAS = np.logspace(-3, 3, 25)


def design(doy):
    t = W * np.asarray(doy, float)
    return np.column_stack([np.ones_like(t), np.cos(t), np.sin(t), np.cos(2 * t), np.sin(2 * t)])


def fit_curve(df):
    X = design(df.date.dt.dayofyear.values)
    c, *_ = np.linalg.lstsq(X, df.q.values, rcond=None)
    return c                                   # a0, a1, b1, a2, b2


def coef_to_targets(c):
    a0 = c[0]
    return np.array([np.log(a0), c[1] / a0, c[2] / a0, c[3] / a0, c[4] / a0])


def targets_to_curve(y, smear=1.0):
    a0 = np.exp(y[0]) * smear
    return np.array([a0, y[1] * a0, y[2] * a0, y[3] * a0, y[4] * a0])


def prep_X(Xd, Xt):
    """standardise on donors; log1p strongly skewed non-negative columns; fill NaN with donor median"""
    Xd, Xt = Xd.copy(), Xt.copy()
    for c in Xd.columns:
        col = Xd[c]
        if col.min() >= 0 and col.skew() > 2:
            Xd[c], Xt[c] = np.log1p(Xd[c]), np.log1p(Xt[c])
    med = Xd.median()
    Xd, Xt = Xd.fillna(med), Xt.fillna(med)
    sd = Xd.std().replace(0, np.nan)
    keep = sd.dropna().index
    mu = Xd[keep].mean()
    return ((Xd[keep] - mu) / sd[keep]).values, ((Xt[keep] - mu) / sd[keep]).values


def ridge_fit_predict(Xd, Y, Xt):
    """ridge per target column; lambda by closed-form LOO-CV on the donors"""
    n, p = Xd.shape
    U, s, Vt = np.linalg.svd(Xd, full_matrices=False)
    preds, lams, cvr2 = [], [], []
    for j in range(Y.shape[1]):
        y = Y[:, j]
        ym = y.mean()
        yc = y - ym
        best = None
        for lam in LAMBDAS:
            d = s ** 2 / (s ** 2 + lam)
            H = (U * d) @ U.T
            res = (yc - H @ yc) / (1 - np.diag(H) - 1.0 / n)
            mse = np.mean(res ** 2)
            if best is None or mse < best[0]:
                best = (mse, lam)
        lam = best[1]
        beta = Vt.T @ ((s / (s ** 2 + lam)) * (U.T @ yc))
        preds.append(Xt @ beta + ym)
        lams.append(lam)
        cvr2.append(1 - best[0] / np.var(y))
    return np.column_stack(preds), lams, cvr2


def knn_predict(Xd, Y, Xt, k=5):
    out = []
    for x in Xt:
        d = np.sqrt(((Xd - x) ** 2).sum(axis=1))
        i = np.argsort(d)[:k]
        w = 1.0 / np.maximum(d[i], 1e-6)
        out.append((Y[i] * w[:, None]).sum(axis=0) / w.sum())
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", default="/uufs/chpc.utah.edu/common/home/johnsonrc-group2/CARAVAN/caravan_unified/timeseries/csv/akmaritime")
    ap.add_argument("--attrs", default="data/attributes_v4/attributes_hydroatlas_akmaritime_eval_v1.csv")
    ap.add_argument("--assign", default="data/protocol/basin_assignments_v4.csv")
    ap.add_argument("--obs", default="results/common_gate_v4/observations.parquet")
    ap.add_argument("--out", default="results/common_gate_v4")
    ap.add_argument("--diag", default="results/fourier_benchmark_v4")
    ap.add_argument("--train-start", default="1981-10-01")
    ap.add_argument("--train-end", default="2010-09-30")
    ap.add_argument("--score-start", default="2010-10-01")
    ap.add_argument("--score-end", default="2024-09-30")
    ap.add_argument("--min-days", type=int, default=730)
    ap.add_argument("--min-months", type=int, default=6)
    ap.add_argument("--knn", type=int, default=5)
    ap.add_argument("--prefix", default="bench_fourier")
    a = ap.parse_args()
    os.makedirs(a.diag, exist_ok=True)

    asg = pd.read_csv(a.assign, dtype=str)
    asg = asg[asg.eval_status == "evaluated"].copy()
    asg["g"] = asg.basin_id.str.replace("akmaritime_", "", regex=False)
    gauges = asg.g.tolist()
    print(f"evaluated gauges: {len(gauges)}")

    at = pd.read_csv(a.attrs, dtype={"site_no": str})
    at["site_no"] = at.site_no.str.replace("akmaritime_", "", regex=False).str.zfill(8)
    at = at.set_index("site_no")
    miss_cols = [c for c in STATICS if c not in at.columns]
    if miss_cols:
        raise SystemExit(f"attribute columns missing: {miss_cols}")
    miss_g = [g for g in gauges if g not in at.index]
    if miss_g:
        raise SystemExit(f"gauges missing from attribute file: {miss_g}")
    A = at.loc[gauges, STATICS].apply(pd.to_numeric, errors="coerce")

    obs = pd.read_parquet(a.obs)
    gid_dtype = obs.gauge_id.dtype
    dates = pd.date_range(a.score_start, a.score_end, freq="D")
    doy_s = dates.dayofyear.values

    # ---- training-window curves at every evaluated gauge that qualifies as a donor
    rows, curves = [], {}
    for g in gauges:
        f = os.path.join(a.csv_dir, f"akmaritime_{g}.csv")
        if not os.path.exists(f):
            print(f"  no csv for {g}")
            continue
        ts = pd.read_csv(f, usecols=["date", "streamflow"], parse_dates=["date"])
        tr = ts[(ts.date >= a.train_start) & (ts.date <= a.train_end)].dropna()
        tr = tr.rename(columns={"streamflow": "q"})
        tr = tr[tr.q >= 0]
        n, months = len(tr), tr.date.dt.month.nunique()
        donor = n >= a.min_days and months >= a.min_months
        row = dict(gauge_id=g, n_train_days=n, n_months=months, donor=donor)
        if donor:
            c = fit_curve(tr)
            fitted = design(tr.date.dt.dayofyear.values) @ c
            row.update(dict(zip(["a0", "a1", "b1", "a2", "b2"], c)))
            row["insample_nse_train"] = 1 - np.sum((tr.q - fitted) ** 2) / np.sum((tr.q - tr.q.mean()) ** 2)
            row["amp1_rel"] = np.hypot(c[1], c[2]) / c[0]
            row["peak_doy"] = (np.degrees(np.arctan2(c[2], c[1])) % 360) / 360 * 365.25
            if c[0] > 0:
                curves[g] = c
            else:
                row["donor"] = False
        rows.append(row)
    coefs = pd.DataFrame(rows).set_index("gauge_id")
    donors = [g for g in gauges if g in curves]
    print(f"donors (>= {a.min_days} train days, >= {a.min_months} months): {len(donors)}")
    Yall = pd.DataFrame({g: coef_to_targets(curves[g]) for g in donors}, index=COEF).T

    def predict(donor_set, targets, method):
        Xd, Xt = prep_X(A.loc[donor_set], A.loc[targets])
        Y = Yall.loc[donor_set].values
        if method == "ridge":
            P, lams, cvr2 = ridge_fit_predict(Xd, Y, Xt)
            # Duan smearing for log(a0), from ridge LOO residuals inside the donor set
            n = len(donor_set)
            res = []
            for i in range(n):
                m = np.arange(n) != i
                p, _, _ = ridge_fit_predict(Xd[m], Y[m, :1], Xd[i:i + 1])
                res.append(Y[i, 0] - p[0, 0])
            smear = float(np.mean(np.exp(res)))
        else:
            P, lams, cvr2, smear = knn_predict(Xd, Y, Xt, a.knn), None, None, 1.0
        return P, lams, cvr2, smear

    preds = {}          # run -> {gauge: curve}
    raw = {}            # run -> {gauge: predicted regression targets, before smearing}
    diag = []
    for method in ["ridge", "knn"]:
        # LOO: each evaluated gauge predicted from all donors except itself
        run = f"{a.prefix}_{method}_loo"
        preds[run], raw[run] = {}, {}
        for g in gauges:
            ds = [d for d in donors if d != g]
            P, lams, cvr2, smear = predict(ds, [g], method)
            preds[run][g] = targets_to_curve(P[0], smear)
            raw[run][g] = P[0]
        # spatial5: donors = gauges flagged 'train' for the target's fold
        run = f"{a.prefix}_{method}_spatial5"
        preds[run] = {}
        for k in range(1, 6):
            col = f"TVT_Flag_basinwise_fold{k}"
            tgt = asg[asg[col] == "test"].g.tolist()
            ds = [d for d in donors if d in set(asg[asg[col] == "train"].g)]
            if not tgt:
                continue
            P, lams, cvr2, smear = predict(ds, tgt, method)
            for g, p in zip(tgt, P):
                preds[run][g] = targets_to_curve(p, smear)
            diag.append(dict(method=method, scheme="spatial5", fold=k, n_donors=len(ds), n_targets=len(tgt),
                             smear=smear, **({f"lambda_{c}": l for c, l in zip(COEF, lams)} if lams else {}),
                             **({f"cvR2_{c}": r for c, r in zip(COEF, cvr2)} if cvr2 else {})))
    # in-sample (Tier 2 upper bound)
    preds[f"{a.prefix}_insample"] = {g: curves[g] for g in donors}

    # ---- LOO skill of each coefficient across donors (how predictable is the shape?)
    for method in ["ridge", "knn"]:
        run = f"{a.prefix}_{method}_loo"
        Yp = pd.DataFrame({g: raw[run][g] for g in donors}, index=COEF).T
        r2 = {c: 1 - np.sum((Yall[c] - Yp[c]) ** 2) / np.sum((Yall[c] - Yall[c].mean()) ** 2) for c in COEF}
        diag.append(dict(method=method, scheme="loo", n_donors=len(donors) - 1, n_targets=len(gauges),
                         **{f"looR2_{c}": v for c, v in r2.items()}))
        coefs = coefs.join(Yp.add_prefix(f"{method}_loo_"), how="left")

    # ---- write predictions in the common schema
    for run, d in preds.items():
        frames = []
        for g, c in d.items():
            sim = np.clip(design(doy_s) @ c, 0, None)
            frames.append(pd.DataFrame({"gauge_id": g, "date": dates, "sim": sim}))
        df = pd.concat(frames, ignore_index=True)
        df["gauge_id"] = df.gauge_id.astype(gid_dtype) if gid_dtype != object else df.gauge_id
        df.to_parquet(os.path.join(a.out, f"{run}.parquet"), index=False)
        print(f"wrote {a.out}/{run}.parquet  ({df.gauge_id.nunique()} gauges)")

    coefs.to_csv(os.path.join(a.diag, "donor_curves.csv"))
    pd.DataFrame(diag).to_csv(os.path.join(a.diag, "regression_diagnostics.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\nregression diagnostics")
    print(pd.DataFrame(diag).round(3).to_string(index=False))
    print(f"\nin-sample training-window NSE of the 2-harmonic curve (donors): "
          f"median {coefs.insample_nse_train.median():.3f}, IQR {coefs.insample_nse_train.quantile(.25):.3f}-"
          f"{coefs.insample_nse_train.quantile(.75):.3f}")
    print(f"wrote {a.diag}/donor_curves.csv, regression_diagnostics.csv")


if __name__ == "__main__":
    main()
