"""
13_conformal_uncertainty.py
===========================
Distribution-free prediction intervals for the Experiment-2 daily CO2 NEE model.

Motivation: every result in Experiments 1-3 is a point estimate. A carbon figure
without an interval cannot be used for compliance reporting. Oulaid et al. (2025)
demonstrate calibrated conformal quantile intervals on this same platform, so the
method is both appropriate and already validated locally.

Two methods, both using the existing chronological split:
  * SPLIT CONFORMAL (Vovk et al.; Angelopoulos & Bates 2023)
      fit on 2018-2021, calibrate residual quantiles on 2022, deploy on 2023.
      Guarantees marginal coverage >= 1-alpha under exchangeability.
      Produces a CONSTANT-WIDTH interval.
  * CONFORMALIZED QUANTILE REGRESSION, CQR (Romano et al. 2019)
      fit lower/upper quantile regressors on 2018-2021, conformalise the
      quantile residuals on 2022, deploy on 2023.
      Produces an ADAPTIVE-WIDTH interval.

Reported: PICP (prediction interval coverage probability) and MPIW (mean
prediction interval width), following Oulaid et al. (2025).

Outputs:
  results/exp2_conformal_coverage.csv   PICP / MPIW by method and nominal level
  results/exp2_conformal_intervals.csv  per-day intervals on the 2023 test year
  figures/exp2_conformal_timeseries.png
  figures/exp2_conformal_calibration.png
"""
import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from _exp2_common import (load, split_masks, design, impute_fit,
                          metrics, RES, FIG, SEED)

os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 130})

TARGET = "CO2_flux"
ALPHAS = [0.20, 0.10, 0.05]        # nominal 80%, 90%, 95%


def split_conformal(res_cal, alpha):
    """Symmetric split-conformal radius from calibration absolute residuals."""
    n = len(res_cal)
    # finite-sample corrected quantile level
    q = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(np.abs(res_cal), q, method="higher"))


def cqr_offset(lo_cal, hi_cal, y_cal, alpha):
    """Conformity scores for CQR (Romano et al. 2019, Eq. 6)."""
    scores = np.maximum(lo_cal - y_cal, y_cal - hi_cal)
    n = len(scores)
    q = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, q, method="higher"))


def picp_mpiw(y, lo, hi):
    inside = (y >= lo) & (y <= hi)
    return float(inside.mean()), float(np.mean(hi - lo))


def main():
    df, feats, meas, _ = load(TARGET)
    tr, va, te = split_masks(df)

    # Train exactly as Experiment 2 does: on the gap-filled target (more rows),
    # so the point model reproduces the reported R2 = 0.381 test performance.
    Xtr = df.loc[tr, feats]
    ytr = df.loc[tr, TARGET]
    keep = ytr.notna()
    Xtr, ytr = Xtr[keep], ytr[keep]
    Xca, yca, _ = design(df, feats, meas, va)
    Xte, yte, idx_te = design(df, feats, meas, te)

    med = impute_fit(Xtr)
    Xtr, Xca, Xte = (Xtr.fillna(med), Xca.fillna(med), Xte.fillna(med))
    ytr, yca, yte = ytr.values, yca.values, yte.values

    print(f"train n={len(ytr)}  calib n={len(yca)}  test n={len(yte)}")

    # ---------------- point model (same as Experiment 2 winner) -------------
    rf = RandomForestRegressor(n_estimators=500, max_depth=12,
                               min_samples_leaf=5, random_state=SEED,
                               n_jobs=-1).fit(Xtr, ytr)
    pt_cal = rf.predict(Xca)
    pt_te = rf.predict(Xte)
    print("point model test:", metrics(yte, pt_te))

    rows, intervals = [], {"date": idx_te, "observed": yte, "point": pt_te}

    # ---------------- 1. split conformal -----------------------------------
    res_cal = yca - pt_cal
    for a in ALPHAS:
        r = split_conformal(res_cal, a)
        lo, hi = pt_te - r, pt_te + r
        p, w = picp_mpiw(yte, lo, hi)
        rows.append(dict(method="split_conformal", nominal=1 - a,
                         PICP=p, MPIW=w, n=len(yte)))
        if abs(a - 0.10) < 1e-9:
            intervals["split_lo"], intervals["split_hi"] = lo, hi

    # ---------------- 2. conformalized quantile regression -----------------
    for a in ALPHAS:
        qlo = GradientBoostingRegressor(loss="quantile", alpha=a / 2,
                                        n_estimators=300, max_depth=3,
                                        learning_rate=0.05,
                                        random_state=SEED).fit(Xtr, ytr)
        qhi = GradientBoostingRegressor(loss="quantile", alpha=1 - a / 2,
                                        n_estimators=300, max_depth=3,
                                        learning_rate=0.05,
                                        random_state=SEED).fit(Xtr, ytr)
        lo_cal, hi_cal = qlo.predict(Xca), qhi.predict(Xca)
        off = cqr_offset(lo_cal, hi_cal, yca, a)
        lo, hi = qlo.predict(Xte) - off, qhi.predict(Xte) + off
        p, w = picp_mpiw(yte, lo, hi)
        rows.append(dict(method="CQR", nominal=1 - a,
                         PICP=p, MPIW=w, n=len(yte)))
        if abs(a - 0.10) < 1e-9:
            intervals["cqr_lo"], intervals["cqr_hi"] = lo, hi

    # ---------------- 3. naive (uncalibrated) quantile regression ----------
    # included to show what conformalisation actually buys
    for a in ALPHAS:
        qlo = GradientBoostingRegressor(loss="quantile", alpha=a / 2,
                                        n_estimators=300, max_depth=3,
                                        learning_rate=0.05,
                                        random_state=SEED).fit(Xtr, ytr)
        qhi = GradientBoostingRegressor(loss="quantile", alpha=1 - a / 2,
                                        n_estimators=300, max_depth=3,
                                        learning_rate=0.05,
                                        random_state=SEED).fit(Xtr, ytr)
        lo, hi = qlo.predict(Xte), qhi.predict(Xte)
        p, w = picp_mpiw(yte, lo, hi)
        rows.append(dict(method="naive_QR", nominal=1 - a,
                         PICP=p, MPIW=w, n=len(yte)))

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "exp2_conformal_coverage.csv"), index=False)
    print("\n", out.round(3).to_string(index=False))

    iv = pd.DataFrame(intervals)
    iv.to_csv(os.path.join(RES, "exp2_conformal_intervals.csv"), index=False)

    # ---------------- figures ---------------------------------------------
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for k, (name, lo_k, hi_k, col) in enumerate([
            ("Split conformal (constant width)", "split_lo", "split_hi", "tab:blue"),
            ("CQR (adaptive width)", "cqr_lo", "cqr_hi", "tab:green")]):
        a = ax[k]
        a.fill_between(iv["date"], iv[lo_k], iv[hi_k], alpha=0.28, color=col,
                       label="90% prediction interval")
        a.plot(iv["date"], iv["point"], lw=1.0, color=col, label="prediction")
        miss = (iv["observed"] < iv[lo_k]) | (iv["observed"] > iv[hi_k])
        a.scatter(iv["date"][~miss], iv["observed"][~miss], s=7, color="k",
                  label="observed (covered)", zorder=3)
        a.scatter(iv["date"][miss], iv["observed"][miss], s=16, color="red",
                  marker="x", label="observed (missed)", zorder=4)
        p, w = picp_mpiw(iv["observed"].values, iv[lo_k].values, iv[hi_k].values)
        a.set_title(f"{name} — PICP {p:.3f}, MPIW {w:.2f}")
        a.set_ylabel("CO$_2$ flux (µmol m$^{-2}$ s$^{-1}$)")
        a.legend(fontsize=7, ncol=4, loc="upper left")
    ax[1].set_xlabel("2023 test year")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "exp2_conformal_timeseries.png"))
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for meth, mk in [("split_conformal", "o"), ("CQR", "s"), ("naive_QR", "^")]:
        d = out[out.method == meth]
        ax[0].plot(d["nominal"], d["PICP"], marker=mk, label=meth)
        ax[1].plot(d["nominal"], d["MPIW"], marker=mk, label=meth)
    ax[0].plot([0.75, 1.0], [0.75, 1.0], "k--", lw=1, label="ideal")
    ax[0].set_xlabel("nominal coverage"); ax[0].set_ylabel("PICP (empirical)")
    ax[0].set_title("Calibration"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("nominal coverage")
    ax[1].set_ylabel("MPIW (µmol m$^{-2}$ s$^{-1}$)")
    ax[1].set_title("Interval width"); ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "exp2_conformal_calibration.png"))
    plt.close(fig)
    print("\nwrote figures + results")


if __name__ == "__main__":
    main()
