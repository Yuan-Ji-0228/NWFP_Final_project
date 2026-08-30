"""
06a_ec_gapfill.py
=================
EXPERIMENT 2 pre-processing: gap-fill the 30-min eddy-covariance CO2 and CH4
fluxes BEFORE daily aggregation and LSTM training.

Method (as specified in the literature review, following Bloor et al. 2023 [11]
and Irvin et al. 2021 [3]):
    * Short gaps  (< 7 days)  -> Marginal Distribution Sampling (MDS).
    * Long gaps   (>= 7 days) -> Random Forest on the full biophysical variable
      set (Irvin [3] warns explicitly against PCA-reduced inputs, so we use all
      available drivers).

MDS (Reichstein et al. 2005, the standard EC approach): a missing half-hour is
filled with the mean flux of records that are (a) within a +/- window of days,
and (b) have similar meteorological conditions (SW radiation, air temperature,
VPD) within given tolerances. We widen the window in stages until enough
look-alikes are found.

A gap-fill provenance flag is kept for every half-hour:
    0 = measured, 1 = MDS-filled, 2 = RF-filled.
This lets Chapter 4 report metrics on measured points only.

Outputs:
    ec_30min_gapfilled.parquet   (adds *_filled and *_fillflag columns)
"""

import os
import numpy as np
import pandas as pd

DATA = os.environ.get("NWFP_OUT", "../data")
SHORT_GAP = 7 * 48         # 7 days in 30-min slots
MET = ["SWIN", "TA", "VPD"]  # meteo conditions used to match look-alikes

# MDS tolerances (Reichstein 2005 defaults)
TOL = {"SWIN": 50.0, "TA": 2.5, "VPD": 5.0}   # units: W/m2, degC, hPa
WINDOWS = [7, 14, 28]      # +/- days, widened in stages


def gap_segments(isna):
    segs, start = [], None
    for i, v in enumerate(isna):
        if v and start is None:
            start = i
        elif not v and start is not None:
            segs.append((start, i - 1)); start = None
    if start is not None:
        segs.append((start, len(isna) - 1))
    return segs


def mds_fill(df, target):
    """Marginal Distribution Sampling for short gaps."""
    y = df[target].values.copy()
    flag = np.zeros(len(y), dtype=int)
    flag[np.isnan(df[target].values)] = -1   # mark all missing tentatively
    met = {m: df[m].values for m in MET if m in df.columns}
    doy = df.index.dayofyear.values
    tod = df.index.hour.values * 2 + (df.index.minute.values // 30)  # slot of day

    isna = np.isnan(df[target].values)
    segs = [s for s in gap_segments(isna) if (s[1] - s[0] + 1) < SHORT_GAP]

    valid_idx = np.where(~isna)[0]
    for (a, b) in segs:
        for t in range(a, b + 1):
            filled = False
            for w in WINDOWS:
                # candidate windows: same time-of-day +/- w days, met within tol
                lo, hi = t - w * 48, t + w * 48
                cand = valid_idx[(valid_idx >= max(0, lo)) & (valid_idx <= min(len(y) - 1, hi))]
                if len(cand) == 0:
                    continue
                # match time-of-day within +/-1 slot
                cand = cand[np.abs(tod[cand] - tod[t]) <= 1]
                # match meteorology
                ok = np.ones(len(cand), dtype=bool)
                for m in met:
                    if not np.isnan(met[m][t]):
                        ok &= np.abs(met[m][cand] - met[m][t]) <= TOL[m]
                cand = cand[ok]
                if len(cand) >= 5:
                    y[t] = np.nanmean(df[target].values[cand])
                    flag[t] = 1
                    filled = True
                    break
            # if not filled, leave for RF stage (flag stays -1)
    return y, flag


def rf_fill(df, target, y_partial, flag):
    """Random forest for the remaining (long-gap) points."""
    from sklearn.ensemble import RandomForestRegressor
    drivers = [c for c in ["SWIN", "TA", "VPD", "RH", "PA", "WS", "USTAR", "PPFD", "RN"]
               if c in df.columns]
    # cyclical time
    X = df[drivers].copy()
    doy = df.index.dayofyear.values
    X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    tod = df.index.hour.values + df.index.minute.values / 60
    X["tod_sin"] = np.sin(2 * np.pi * tod / 24)
    X["tod_cos"] = np.cos(2 * np.pi * tod / 24)
    X = X.fillna(X.median())

    measured = flag == 0
    if measured.sum() < 100:
        return y_partial, flag
    rf = RandomForestRegressor(n_estimators=200, max_depth=15,
                               min_samples_leaf=5, n_jobs=-1, random_state=42)
    rf.fit(X[measured], df[target].values[measured])

    need = flag == -1        # still missing after MDS
    if need.sum():
        y_partial[need] = rf.predict(X[need])
        flag[need] = 2
    return y_partial, flag


def main():
    ec = pd.read_parquet(os.path.join(DATA, "ec_30min_qc.parquet")).set_index("Datetime")
    for target in ["CO2_flux", "CH4_flux"]:
        # measured flag starts at 0 for present, -1 for missing
        flag0 = np.where(ec[target].isna().values, -1, 0)
        y_mds, flag = mds_fill(ec, target)
        # keep measured values intact
        y_mds[flag0 == 0] = ec[target].values[flag0 == 0]
        flag[flag0 == 0] = 0
        y_full, flag = rf_fill(ec, target, y_mds, flag)
        ec[f"{target}_filled"] = y_full
        ec[f"{target}_fillflag"] = flag
        n = len(flag)
        print(f"{target}: measured {100*(flag==0).mean():.0f}% | "
              f"MDS {100*(flag==1).mean():.0f}% | RF {100*(flag==2).mean():.0f}% | "
              f"still-NA {100*(flag==-1).mean():.0f}%")
    ec.reset_index().to_parquet(os.path.join(DATA, "ec_30min_gapfilled.parquet"))
    print("saved -> ec_30min_gapfilled.parquet")


if __name__ == "__main__":
    main()
