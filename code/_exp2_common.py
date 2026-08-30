"""
_exp2_common.py
===============
Shared loader replicating exactly the Experiment-2 feature construction in
07_experiment2_full.py, so that scripts 13-15 operate on identical inputs.
"""
import os
import numpy as np
import pandas as pd

DATA = os.environ.get("NWFP_OUT", "../data")
FIG = os.environ.get("NWFP_FIG", "../figures")
RES = os.environ.get("NWFP_RES", "../results")

SEED = 42
C4 = "Catchment 4 After  2013/08/13"

# unit conversions
CO2_UMOL_TO_GC_DAY = 12.011e-6 * 86400      # umol CO2 m-2 s-1 -> g C m-2 d-1
CH4_NMOL_TO_GC_DAY = 12.011e-9 * 86400      # nmol CH4 m-2 s-1 -> g C m-2 d-1

BOUNDS = {"CO2_flux": (-40, 40), "CH4_flux": (-100, 500)}


def _clean(y, p):
    m = ~(np.isnan(y) | np.isnan(p))
    return y[m], p[m]


def metrics(y, p):
    y, p = _clean(np.asarray(y, float), np.asarray(p, float))
    if len(y) < 3:
        return dict(n=len(y), R2=np.nan, RMSE=np.nan, MAE=np.nan)
    e = p - y
    ss = np.sum((y - y.mean()) ** 2)
    return dict(n=int(len(y)),
                R2=float(1 - np.sum(e ** 2) / ss) if ss > 0 else np.nan,
                RMSE=float(np.sqrt(np.mean(e ** 2))),
                MAE=float(np.mean(np.abs(e))))


def load(target="CO2_flux"):
    """Identical to 07_experiment2_full.py::load()."""
    ec = pd.read_parquet(os.path.join(DATA, "daily_ec_gapfilled.parquet"))
    w = pd.read_parquet(os.path.join(DATA, "daily_water_features.parquet"))

    for base in ["CO2_flux", "CH4_flux"]:
        lo, hi = BOUNDS[base]
        for col in [base, f"{base}_meas"]:
            if col in ec.columns:
                ec[col] = ec[col].where((ec[col] >= lo) & (ec[col] <= hi), np.nan)

    extra = {}
    for src, dst in [
        (f"Soil Moisture @ 10cm Depth (%) [{C4}]", "soil_moist"),
        (f"Soil Temperature @ 15cm Depth (oC) [{C4}]", "soil_temp"),
        ("Precipitation (mm) [Site]", "rain"),
        ("API", "API"),
        ("days_since_fertiliser", "days_since_fert"),
        ("last_N_kg_ha", "last_N"),
    ]:
        if src in w.columns:
            extra[dst] = w[src]
    df = ec.join(pd.DataFrame(extra, index=w.index), how="left")

    for L in [1, 2, 3, 7, 14]:
        df[f"flux_lag{L}"] = df[target].shift(L)
    for R in [7, 14]:
        df[f"flux_roll{R}"] = df[target].shift(1).rolling(
            R, min_periods=max(1, R // 2)).mean()

    meas = f"{target}_meas"
    ar = [f"flux_lag{L}" for L in [1, 2, 3, 7, 14]] + \
         [f"flux_roll{R}" for R in [7, 14]]
    feats = [c for c in ["TA", "RH", "VPD", "PA", "WS", "SWIN", "PPFD", "RN",
                         "USTAR", "soil_moist", "soil_temp", "rain", "API",
                         "doy_sin", "doy_cos", "days_since_fert", "last_N"] + ar
             if c in df.columns and df[c].notna().mean() > 0.4]
    return df, feats, meas, ar


def split_masks(df):
    return (df["year"].between(2018, 2021),
            df["year"] == 2022,
            df["year"] == 2023)


def design(df, feats, meas, mask):
    """Rows where features are usable and the MEASURED target exists."""
    m = mask & df[meas].notna()
    X = df.loc[m, feats]
    y = df.loc[m, meas]
    return X, y, df.index[m]


def impute_fit(Xtr):
    return Xtr.median()
