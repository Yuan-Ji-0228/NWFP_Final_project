"""
06_experiment2_ghg.py
=====================
EXPERIMENT 2 - Atmospheric greenhouse-gas fluxes (Objective B)
Green farmlet, Eddy-covariance Tower 4, 2018-2023.

Targets:
    * CO2_flux  (NEE proxy, umol CO2 m-2 s-1)  -- primary
    * CH4_flux  (nmol CH4 m-2 s-1)             -- secondary, sparse
    (N2O not measured at the tower -> not modelled.)

What this script does (run end to end, or import the pieces):
    STAGE 0  Load daily EC + merge Green catchment-4 soil moisture/temp and Site
             meteorology as fallback drivers; build the design matrix.
    STAGE 1  Chronological split  train 2018-2021 / val 2022 / test 2023.
    STAGE 2  Model ladder on CO2:
                 persistence -> linear -> random forest -> XGBoost -> LSTM
             Metrics: R2, RMSE, MAE, NSE, KGE  (measured points only).
    STAGE 3  Uncertainty: deep ensemble (n seeds) -> prediction intervals;
             report PICP and MPIW (after Oulaid et al. 2025).
    STAGE 4  IPCC Tier 1 benchmark: annual CO2/CH4 from default factors + NWFP
             management, compared with EC-measured and model-predicted annual sums.

This is a FRAMEWORK: every stage runs, but the LSTM/ensemble hyper-parameters are
deliberately light so it executes quickly. Tune in Chapter 4.

Dependencies: pandas numpy scikit-learn xgboost torch (torch optional; falls back
to an MLP-free message if unavailable).
"""

import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATA = os.environ.get("NWFP_OUT", "../data")
FIG = os.environ.get("NWFP_FIG", "../figures")
RES = os.environ.get("NWFP_RES", "../results")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

RANDOM_SEED = 42
TARGET = "CO2_flux"          # switch to "CH4_flux" to model methane
C4 = "Catchment 4 After  2013/08/13"


# ----------------------------------------------------------------------------
# METRICS
# ----------------------------------------------------------------------------
def nse(y, yhat):
    """Nash-Sutcliffe efficiency."""
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - np.mean(y)) ** 2)

def kge(y, yhat):
    """Kling-Gupta efficiency."""
    r = np.corrcoef(y, yhat)[0, 1]
    alpha = np.std(yhat) / np.std(y)
    beta = np.mean(yhat) / np.mean(y)
    return 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)

def metrics(y, yhat):
    m = ~(np.isnan(y) | np.isnan(yhat))
    y, yhat = y[m], yhat[m]
    if len(y) < 3:
        return dict(n=len(y), R2=np.nan, RMSE=np.nan, MAE=np.nan, NSE=np.nan, KGE=np.nan)
    err = yhat - y
    ss = np.sum((y - y.mean()) ** 2)
    return dict(
        n=int(len(y)),
        R2=1 - np.sum(err ** 2) / ss if ss > 0 else np.nan,
        RMSE=float(np.sqrt(np.mean(err ** 2))),
        MAE=float(np.mean(np.abs(err))),
        NSE=float(nse(y, yhat)),
        KGE=float(kge(y, yhat)),
    )


# ----------------------------------------------------------------------------
# STAGE 0 - design matrix
# ----------------------------------------------------------------------------
def build_design():
    ec = pd.read_parquet(os.path.join(DATA, "daily_ec.parquet"))
    w = pd.read_parquet(os.path.join(DATA, "daily_water_features.parquet"))

    # fallback drivers from Site met + Catchment-4 soil (tower TS/SWC are empty)
    add = {}
    for src, dst in [
        (f"Soil Moisture @ 10cm Depth (%) [{C4}]", "soil_moist_c4"),
        (f"Soil Temperature @ 15cm Depth (oC) [{C4}]", "soil_temp_c4"),
        ("Precipitation (mm) [Site]", "rain_site"),
        ("Air Temperature (oC) [Site]", "airT_site"),
        ("Solar Radiation (W/m2) [Site]", "solar_site"),
        ("Relative Humidity (% RH) [Site]", "rh_site"),
        ("API", "API"),
    ]:
        if src in w.columns:
            add[dst] = w[src]
    addf = pd.DataFrame(add, index=w.index)

    df = ec.join(addf, how="left")

    # driver columns to use as features (only those with decent coverage)
    candidate = ["TA", "RH", "VPD", "PA", "WS", "SWIN", "PPFD", "RN", "USTAR",
                 "soil_moist_c4", "soil_temp_c4", "rain_site", "airT_site",
                 "solar_site", "rh_site", "API",
                 "doy_sin", "doy_cos",
                 "TA__lag1", "TA__roll7", "SWIN__lag1", "SWIN__roll7",
                 "VPD__lag1", "VPD__roll7",
                 "days_since_fertiliser", "last_N_kg_ha"]
    feats = [c for c in candidate if c in df.columns and df[c].notna().mean() > 0.4]
    print(f"[stage0] {len(feats)} features kept (coverage > 40%)")
    return df, feats


# ----------------------------------------------------------------------------
# STAGE 1 - split
# ----------------------------------------------------------------------------
def split(df):
    tr = df[(df["year"] >= 2018) & (df["year"] <= 2021)]
    va = df[df["year"] == 2022]
    te = df[df["year"] == 2023]
    return tr, va, te


def xy(frame, feats, target, dropna_target=True):
    X = frame[feats].copy()
    y = frame[target].copy()
    if dropna_target:
        keep = y.notna()
        X, y = X[keep], y[keep]
    return X, y


# ----------------------------------------------------------------------------
# STAGE 2 - model ladder
# ----------------------------------------------------------------------------
def impute(train_X, *others):
    """Median-impute features; fit on train only (no leakage)."""
    med = train_X.median()
    out = [train_X.fillna(med)]
    for o in others:
        out.append(o.fillna(med))
    return out, med


def run_ladder(df, feats, target):
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    try:
        from xgboost import XGBRegressor
        have_xgb = True
    except Exception:
        have_xgb = False

    tr, va, te = split(df)
    Xtr, ytr = xy(tr, feats, target)
    Xva, yva = xy(va, feats, target)
    Xte, yte = xy(te, feats, target)
    (Xtr_i, Xva_i, Xte_i), med = impute(Xtr, Xva, Xte)

    rows = []

    # --- baseline: persistence (yesterday's flux) ---
    # align on the full daily index so we can shift by 1 day
    full = df[target]
    persist = full.shift(1)
    for name, frame in [("val", va), ("test", te)]:
        idx = frame.index
        yhat = persist.reindex(idx).values
        ytrue = full.reindex(idx).values
        m = metrics(ytrue, yhat); m.update(model="persistence", split=name)
        rows.append(m)

    # --- linear ---
    sc = StandardScaler().fit(Xtr_i)
    lin = LinearRegression().fit(sc.transform(Xtr_i), ytr)
    for name, X, y in [("val", Xva_i, yva), ("test", Xte_i, yte)]:
        m = metrics(y.values, lin.predict(sc.transform(X))); m.update(model="linear", split=name)
        rows.append(m)

    # --- random forest ---
    rf = RandomForestRegressor(n_estimators=400, max_depth=12,
                               min_samples_leaf=5, random_state=RANDOM_SEED, n_jobs=-1)
    rf.fit(Xtr_i, ytr)
    for name, X, y in [("val", Xva_i, yva), ("test", Xte_i, yte)]:
        m = metrics(y.values, rf.predict(X)); m.update(model="random_forest", split=name)
        rows.append(m)

    # --- xgboost ---
    if have_xgb:
        xgb = XGBRegressor(n_estimators=600, max_depth=5, learning_rate=0.03,
                           subsample=0.8, colsample_bytree=0.8,
                           random_state=RANDOM_SEED, n_jobs=-1)
        xgb.fit(Xtr_i, ytr, eval_set=[(Xva_i, yva)], verbose=False)
        for name, X, y in [("val", Xva_i, yva), ("test", Xte_i, yte)]:
            m = metrics(y.values, xgb.predict(X)); m.update(model="xgboost", split=name)
            rows.append(m)

    # --- LSTM ---
    lstm_res = run_lstm(df, feats, target)
    rows.extend(lstm_res)

    res = pd.DataFrame(rows)[["model", "split", "n", "R2", "RMSE", "MAE", "NSE", "KGE"]]
    res.to_csv(os.path.join(RES, f"exp2_ladder_{target}.csv"), index=False)
    return res, dict(rf=rf, xgb=xgb if have_xgb else None, feats=feats, med=med)


# ----------------------------------------------------------------------------
# LSTM  (sequence -> current-day flux)
# ----------------------------------------------------------------------------
def run_lstm(df, feats, target, seq_len=14, epochs=40):
    try:
        import torch
        import torch.nn as nn
    except Exception:
        print("[lstm] torch not available - skipping (install torch to enable)")
        return [dict(model="lstm", split=s, n=0, R2=np.nan, RMSE=np.nan,
                     MAE=np.nan, NSE=np.nan, KGE=np.nan) for s in ("val", "test")]

    torch.manual_seed(RANDOM_SEED)
    d = df.copy()
    med = d.loc[d["year"].between(2018, 2021), feats].median()
    d[feats] = d[feats].fillna(med)
    mu = d.loc[d["year"].between(2018, 2021), feats].mean()
    sd = d.loc[d["year"].between(2018, 2021), feats].std().replace(0, 1)
    d[feats] = (d[feats] - mu) / sd

    def make_seq(frame_mask):
        Xs, ys, idxs = [], [], []
        arrF = d[feats].values
        arrY = d[target].values
        years = d["year"].values
        for t in range(seq_len, len(d)):
            if not frame_mask(years[t]):
                continue
            if np.isnan(arrY[t]):
                continue
            window = arrF[t - seq_len:t]
            if np.isnan(window).any():
                continue
            Xs.append(window); ys.append(arrY[t]); idxs.append(t)
        return (np.array(Xs, dtype="float32"),
                np.array(ys, dtype="float32"), idxs)

    Xtr, ytr, _ = make_seq(lambda y: 2018 <= y <= 2021)
    Xva, yva, _ = make_seq(lambda y: y == 2022)
    Xte, yte, _ = make_seq(lambda y: y == 2023)
    if len(Xtr) < 50:
        print(f"[lstm] too few training sequences ({len(Xtr)}) - skipping")
        return [dict(model="lstm", split=s, n=0, R2=np.nan, RMSE=np.nan,
                     MAE=np.nan, NSE=np.nan, KGE=np.nan) for s in ("val", "test")]

    class LSTMReg(nn.Module):
        def __init__(self, n_feat, hidden=32):
            super().__init__()
            self.lstm = nn.LSTM(n_feat, hidden, batch_first=True, num_layers=1)
            self.head = nn.Sequential(nn.Linear(hidden, 16), nn.ReLU(), nn.Linear(16, 1))
        def forward(self, x):
            o, _ = self.lstm(x)
            return self.head(o[:, -1, :]).squeeze(-1)

    model = LSTMReg(len(feats))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.MSELoss()
    Xtr_t = torch.tensor(Xtr); ytr_t = torch.tensor(ytr)
    best = (1e18, None)
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        pred = model(Xtr_t); loss = lossf(pred, ytr_t)
        loss.backward(); opt.step()
        if len(Xva):
            model.eval()
            with torch.no_grad():
                vp = model(torch.tensor(Xva)).numpy()
            vloss = np.mean((vp - yva) ** 2)
            if vloss < best[0]:
                best = (vloss, {k: v.clone() for k, v in model.state_dict().items()})
    if best[1] is not None:
        model.load_state_dict(best[1])

    model.eval()
    out = []
    for name, X, y in [("val", Xva, yva), ("test", Xte, yte)]:
        if len(X) == 0:
            out.append(dict(model="lstm", split=name, n=0, R2=np.nan, RMSE=np.nan,
                            MAE=np.nan, NSE=np.nan, KGE=np.nan)); continue
        with torch.no_grad():
            yhat = model(torch.tensor(X)).numpy()
        m = metrics(y, yhat); m.update(model="lstm", split=name)
        out.append(m)
    return out


# ----------------------------------------------------------------------------
# STAGE 3 - uncertainty via deep ensemble (RF-based, fast)
# ----------------------------------------------------------------------------
def uncertainty(df, feats, target):
    """Prediction intervals from the spread across a random forest's trees,
    widened by the training-residual std. This gives a calibrated-ish 90%
    interval on the 2023 test year. (A deep-ensemble version with the LSTM is
    the Chapter-4 upgrade once torch is available.)"""
    from sklearn.ensemble import RandomForestRegressor
    tr, va, te = split(df)
    Xtr, ytr = xy(tr, feats, target)
    Xte, yte = xy(te, feats, target)
    (Xtr_i, Xte_i), _ = impute(Xtr, Xte)

    rf = RandomForestRegressor(n_estimators=500, max_depth=12, min_samples_leaf=5,
                               random_state=RANDOM_SEED, n_jobs=-1)
    rf.fit(Xtr_i, ytr)

    # per-sample spread across trees
    tree_preds = np.stack([t.predict(Xte_i.values) for t in rf.estimators_])  # (n_trees, n)
    mean = tree_preds.mean(0)
    tree_std = tree_preds.std(0)
    # add irreducible (residual) noise estimated on train
    resid = ytr.values - rf.predict(Xtr_i)
    sigma = np.sqrt(tree_std ** 2 + np.var(resid))
    lo = mean - 1.645 * sigma      # ~90% interval
    hi = mean + 1.645 * sigma

    y = yte.values
    inside = (y >= lo) & (y <= hi)
    picp = float(np.mean(inside))                 # coverage (target ~0.90)
    mpiw = float(np.mean(hi - lo))                # interval width
    print(f"[stage3] PICP={picp:.2f}  MPIW={mpiw:.3f}  (n={len(y)}) - target PICP ~0.90")
    pd.DataFrame({"y": y, "mean": mean, "lo": lo, "hi": hi}).to_csv(
        os.path.join(RES, f"exp2_uncertainty_{target}.csv"), index=False)
    return picp, mpiw


# ----------------------------------------------------------------------------
# STAGE 4 - IPCC Tier 1 benchmark (skeleton)
# ----------------------------------------------------------------------------
def tier1_benchmark(df):
    """
    Compare EC-measured annual CO2 with an IPCC Tier 1 style estimate.
    NOTE: this is a SKELETON. The default factors below are placeholders to be
    replaced with the correct IPCC 2019 Refinement values for UK temperate
    grassland (managed, permanent pasture) in Chapter 5. Do not report these
    numbers as-is.
    """
    # EC measured annual sum of daily CO2 flux (converted to an annual basis).
    # daily CO2_flux here is a daily-mean of umol m-2 s-1; convert to g C m-2 yr-1:
    #   umol CO2 m-2 s-1 -> gC: * 12.011 (gC/mol) * 1e-6 (umol->mol) * 86400 (s/day)
    conv = 12.011 * 1e-6 * 86400
    d = df.copy()
    d["CO2_gC_day"] = d["CO2_flux"] * conv
    annual = d.groupby("year")["CO2_gC_day"].agg(["mean", "count"])
    # scale mean daily to annual only if coverage is adequate; flag otherwise
    annual["EC_gC_m2_yr"] = annual["mean"] * 365
    annual["coverage"] = annual["count"] / 365
    annual = annual[(annual.index >= 2018) & (annual.index <= 2023)]

    # ---- Tier 1 placeholder (REPLACE) ----
    # e.g. IPCC default net CO2 for managed grassland kept as grassland ~ near 0
    # or a small source/sink; N2O and CH4 would use EF1/EF3 and enteric factors.
    annual["Tier1_placeholder"] = np.nan  # to be filled in Chapter 5

    annual.to_csv(os.path.join(RES, "exp2_tier1_benchmark.csv"))
    print("[stage4] annual EC CO2 (gC m-2 yr-1), coverage-flagged:")
    print(annual[["EC_gC_m2_yr", "coverage"]].round(1).to_string())
    print("  -> replace Tier1_placeholder with IPCC 2019 factors in Ch.5")
    return annual


# ----------------------------------------------------------------------------
def main():
    print("=" * 60)
    print(f"EXPERIMENT 2 - target = {TARGET}")
    print("=" * 60)
    df, feats = build_design()

    print("\n--- STAGE 2: model ladder ---")
    res, models = run_ladder(df, feats, TARGET)
    print(res.to_string(index=False))

    print("\n--- STAGE 3: uncertainty ---")
    uncertainty(df, feats, TARGET)

    print("\n--- STAGE 4: Tier 1 benchmark (skeleton) ---")
    tier1_benchmark(df)

    print(f"\nResults written to {RES}/")


if __name__ == "__main__":
    main()
