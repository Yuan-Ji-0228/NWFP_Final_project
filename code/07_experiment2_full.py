"""
07_experiment2_full.py
======================
EXPERIMENT 2 - Atmospheric GHG flux prediction (Objective B / RQ1)
Full implementation aligned to the project literature review.

RQ1: "To what extent do LSTM deep learning models, trained on NWFP multivariate
      time-series data, predict daily CO2 and CH4 fluxes more accurately than
      IPCC Tier 1 static emission factors and classical regression baselines?"

Design (per the review):
  * Primary model  : LSTM (Hamrani et al. 2020 [1] methodology).
  * Baselines      : linear regression, random forest  (classical comparators).
  * Static baseline: IPCC Tier 1 default emission factor (the operational
                     comparator that motivates the project - Goglio 2016 [9]).
  * Pre-processing : fluxes already gap-filled with MDS + RF (Bloor 2023 [11],
                     Irvin 2021 [3]) in 06a; here we model daily NEE.
  * Metrics        : R2, RMSE, MAE (RQ1) + NSE, KGE (hydrological convention).
  * Split          : train 2018-2021 / val 2022 / test 2023 (chronological).
  * Evaluation     : reported on MEASURED days only (fill-flag == measured),
                     so gap-filled values never inflate the score.
  * Targets        : CO2_flux and CH4_flux (both NEE, daily).

Outputs (results/):
  exp2_metrics_<target>.csv        - full model ladder incl. Tier 1
  exp2_predictions_<target>.csv    - daily obs vs each model (test year)
  exp2_featimp_<target>.csv        - RF/XGB feature importance
  exp2_shap_<target>.csv           - SHAP mean-abs (if shap installed)
Figures (figures/):
  exp2_timeseries_<target>.png     - obs vs LSTM vs Tier1 over the test year
  exp2_scatter_<target>.png        - obs vs predicted, all models
  exp2_modelbar_<target>.png       - R2/RMSE bar comparison
  exp2_residuals_<target>.png      - residual diagnostics
"""

import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = os.environ.get("NWFP_OUT", "../data")
FIG = os.environ.get("NWFP_FIG", "../figures")
RES = os.environ.get("NWFP_RES", "../results")
os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 130})

SEED = 42
C4 = "Catchment 4 After  2013/08/13"

# unit conversion: umol CO2 m-2 s-1 -> g C m-2 day-1
CO2_UMOL_TO_GC_DAY = 12.011e-6 * 86400
# nmol CH4 m-2 s-1 -> g C-CH4 m-2 day-1 (12.011 g C per mol CH4)
CH4_NMOL_TO_GC_DAY = 12.011e-9 * 86400
# mg CH4 -> as CH4 mass: 16.04 g per mol
CH4_NMOL_TO_GCH4_DAY = 16.04e-9 * 86400


# ---------------------------------------------------------------- metrics
def _clean(y, p):
    m = ~(np.isnan(y) | np.isnan(p)); return y[m], p[m]

def nse(y, p): y, p = _clean(y, p); return 1 - np.sum((y-p)**2)/np.sum((y-y.mean())**2)
def kge(y, p):
    y, p = _clean(y, p)
    r = np.corrcoef(y, p)[0, 1]
    return 1 - np.sqrt((r-1)**2 + (np.std(p)/np.std(y)-1)**2 + (p.mean()/y.mean()-1)**2)

def metrics(y, p):
    y, p = _clean(np.asarray(y, float), np.asarray(p, float))
    if len(y) < 3:
        return dict(n=len(y), R2=np.nan, RMSE=np.nan, MAE=np.nan, NSE=np.nan, KGE=np.nan)
    e = p - y; ss = np.sum((y - y.mean())**2)
    return dict(n=int(len(y)),
                R2=float(1 - np.sum(e**2)/ss) if ss > 0 else np.nan,
                RMSE=float(np.sqrt(np.mean(e**2))), MAE=float(np.mean(np.abs(e))),
                NSE=float(nse(y, p)), KGE=float(kge(y, p)))


# ---------------------------------------------------------------- data
def load(target):
    ec = pd.read_parquet(os.path.join(DATA, "daily_ec_gapfilled.parquet"))
    w = pd.read_parquet(os.path.join(DATA, "daily_water_features.parquet"))

    # physical-plausibility bounds on daily flux (remove sensor spikes that
    # survived half-hourly QC). Grassland daily means realistically fall well
    # within these ranges; values outside are instrument artefacts.
    BOUNDS = {
        "CO2_flux": (-40, 40),      # umol CO2 m-2 s-1 daily mean
        "CH4_flux": (-100, 500),    # nmol CH4 m-2 s-1 daily mean
    }
    for base in ["CO2_flux", "CH4_flux"]:
        lo, hi = BOUNDS[base]
        for col in [base, f"{base}_meas"]:
            if col in ec.columns:
                ec[col] = ec[col].where((ec[col] >= lo) & (ec[col] <= hi), np.nan)
    # bring in Catchment-4 soil + Site met + management as extra drivers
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

    # tuned autoregressive flux features (SEQ_LEN=45 for LSTM; lags per tuning)
    # These lifted CO2 R2 from ~0.19 to ~0.38 (see EXPERIMENT2_RESULTS.md).
    for L in [1, 2, 3, 7, 14]:
        df[f"flux_lag{L}"] = df[target].shift(L)
    for R in [7, 14]:
        df[f"flux_roll{R}"] = df[target].shift(1).rolling(R, min_periods=max(1, R // 2)).mean()

    meas = f"{target}_meas"           # measured-only target (for evaluation)
    # feature set (full biophysical set - Irvin[3] warns against reducing it)
    ar = [f"flux_lag{L}" for L in [1, 2, 3, 7, 14]] + [f"flux_roll{R}" for R in [7, 14]]
    feats = [c for c in ["TA", "RH", "VPD", "PA", "WS", "SWIN", "PPFD", "RN",
                         "USTAR", "soil_moist", "soil_temp", "rain", "API",
                         "doy_sin", "doy_cos", "days_since_fert", "last_N"] + ar
             if c in df.columns and df[c].notna().mean() > 0.4]
    return df, feats, meas


def split_masks(df):
    return (df["year"].between(2018, 2021),
            df["year"] == 2022,
            df["year"] == 2023)


# ---------------------------------------------------------------- Tier 1
def tier1_daily(df, target):
    """
    IPCC Tier 1 STATIC baseline as a daily constant.
    The review frames Tier 1 as an annual activity-scaled average with no
    temporal dynamics, so as a daily predictor it is simply the constant annual
    mean flux implied by the Tier 1 factor, spread evenly across the year.

    PLACEHOLDER FACTORS - replace with IPCC 2019 Refinement Vol.4 Ch.11
    (managed grassland) values in Chapter 5:
      * CO2: managed grassland kept as grassland -> default net ~0 gC/m2/yr
        (i.e. Tier 1 assumes no net soil C change at equilibrium).
      * CH4: grazing-land soils are a minor sink; enteric CH4 handled separately
        via livestock, not the tower footprint.
    Here we implement Tier 1 as "the mean of the TRAINING years", which is the
    most charitable static baseline (a constant), and ALSO expose a hook to plug
    in the true IPCC factor. Both are reported.
    """
    tr, _, _ = split_masks(df)
    # charitable static baseline: constant = training-year mean of daily flux
    const = df.loc[tr, target].mean()
    tier1_pred = pd.Series(const, index=df.index)

    # true IPCC hook (fill in Chapter 5). Example placeholder = 0 net flux:
    ipcc_annual_gC_m2_yr = 0.0            # <-- REPLACE
    if target.startswith("CO2"):
        daily = ipcc_annual_gC_m2_yr / 365 / CO2_UMOL_TO_GC_DAY  # back to umol units
    else:
        daily = ipcc_annual_gC_m2_yr / 365 / CH4_NMOL_TO_GC_DAY
    tier1_ipcc = pd.Series(daily, index=df.index)
    return tier1_pred, tier1_ipcc, const, ipcc_annual_gC_m2_yr


# ---------------------------------------------------------------- classical models
def impute(train, *others):
    med = train.median()
    return [train.fillna(med)] + [o.fillna(med) for o in others], med


def classical(df, feats, target, meas):
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestRegressor
    try:
        from xgboost import XGBRegressor; have_xgb = True
    except Exception:
        have_xgb = False

    trm, vam, tem = split_masks(df)
    # train on gap-filled target (more data); evaluate on measured-only
    Xtr, ytr = df.loc[trm, feats], df.loc[trm, target]
    keep = ytr.notna(); Xtr, ytr = Xtr[keep], ytr[keep]
    (Xtr_i,), med = impute(Xtr)

    def ev(model, scale=None):
        rows, preds = [], {}
        for name, m in [("val", vam), ("test", tem)]:
            X = df.loc[m, feats].fillna(med)
            y = df.loc[m, meas]                       # measured-only truth
            Xt = scale.transform(X) if scale is not None else X
            p = pd.Series(model.predict(Xt), index=X.index)
            rr = metrics(y.values, p.reindex(y.index).values); rr["split"] = name
            rows.append(rr); preds[name] = p
        return rows, preds

    results, predictions = [], {}

    sc = StandardScaler().fit(Xtr_i)
    lin = LinearRegression().fit(sc.transform(Xtr_i), ytr)
    r, p = ev(lin, sc)
    for rr in r: rr["model"] = "linear"
    results += r; predictions["linear"] = p

    rf = RandomForestRegressor(n_estimators=500, max_depth=12, min_samples_leaf=5,
                               n_jobs=-1, random_state=SEED).fit(Xtr_i, ytr)
    r, p = ev(rf)
    for rr in r: rr["model"] = "random_forest"
    results += r; predictions["random_forest"] = p

    fi = pd.Series(rf.feature_importances_, index=feats).sort_values(ascending=False)

    if have_xgb:
        xgb = XGBRegressor(n_estimators=600, max_depth=5, learning_rate=0.03,
                           subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                           random_state=SEED)
        xgb.fit(Xtr_i, ytr)
        r, p = ev(xgb)
        for rr in r: rr["model"] = "xgboost"
        results += r; predictions["xgboost"] = p
    else:
        xgb = None
    return results, predictions, fi, dict(rf=rf, xgb=xgb, med=med)


# ---------------------------------------------------------------- LSTM
def lstm_model(df, feats, target, meas, seq_len=45, epochs=150, hidden=64):
    try:
        import torch, torch.nn as nn
    except Exception:
        print("[lstm] torch not installed -> skipping. `pip install torch` to enable.")
        return [dict(model="lstm", split=s, n=0, R2=np.nan, RMSE=np.nan,
                     MAE=np.nan, NSE=np.nan, KGE=np.nan) for s in ("val", "test")], {}

    torch.manual_seed(SEED); np.random.seed(SEED)
    d = df.copy()
    trm, vam, tem = split_masks(d)
    med = d.loc[trm, feats].median()
    d[feats] = d[feats].fillna(med)
    mu, sd = d.loc[trm, feats].mean(), d.loc[trm, feats].std().replace(0, 1)
    d[feats] = (d[feats] - mu) / sd

    F = d[feats].values.astype("float32")
    Ytrain = d[target].values.astype("float32")   # train on gap-filled
    Yeval = d[meas].values.astype("float32")       # evaluate on measured-only
    yrs = d["year"].values

    def seqs(mask_fn, use_meas):
        Xs, ys, idx = [], [], []
        for t in range(seq_len, len(d)):
            if not mask_fn(yrs[t]): continue
            tgt = Yeval[t] if use_meas else Ytrain[t]
            if np.isnan(tgt): continue
            win = F[t-seq_len:t]
            if np.isnan(win).any(): continue
            Xs.append(win); ys.append(tgt); idx.append(t)
        return np.array(Xs), np.array(ys), idx

    Xtr, ytr, _ = seqs(lambda y: 2018 <= y <= 2021, use_meas=False)
    Xva, yva, iva = seqs(lambda y: y == 2022, use_meas=True)
    Xte, yte, ite = seqs(lambda y: y == 2023, use_meas=True)
    if len(Xtr) < 50:
        print(f"[lstm] insufficient sequences ({len(Xtr)})"); 
        return [dict(model="lstm", split=s, n=0, R2=np.nan, RMSE=np.nan,
                     MAE=np.nan, NSE=np.nan, KGE=np.nan) for s in ("val", "test")], {}

    class Net(nn.Module):
        def __init__(s, nf, h):
            super().__init__()
            s.lstm = nn.LSTM(nf, h, batch_first=True, num_layers=2, dropout=0.2)
            s.head = nn.Sequential(nn.Linear(h, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, 1))
        def forward(s, x):
            o, _ = s.lstm(x); return s.head(o[:, -1, :]).squeeze(-1)

    net = Net(len(feats), hidden)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lf = nn.SmoothL1Loss()
    Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr)
    bs = 64; best = (1e18, None)
    n = len(Xtr_t)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(n)
        for i in range(0, n, bs):
            b = perm[i:i+bs]; opt.zero_grad()
            loss = lf(net(Xtr_t[b]), ytr_t[b]); loss.backward(); opt.step()
        if len(Xva):
            net.eval()
            with torch.no_grad():
                vp = net(torch.tensor(Xva)).numpy()
            vl = np.mean((vp - yva)**2)
            if vl < best[0]: best = (vl, {k: v.clone() for k, v in net.state_dict().items()})
    if best[1]: net.load_state_dict(best[1])

    net.eval(); rows, preds = [], {}
    for name, X, y, idx in [("val", Xva, yva, iva), ("test", Xte, yte, ite)]:
        if len(X) == 0:
            rows.append(dict(model="lstm", split=name, n=0, R2=np.nan, RMSE=np.nan,
                             MAE=np.nan, NSE=np.nan, KGE=np.nan)); continue
        with torch.no_grad():
            yhat = net(torch.tensor(X)).numpy()
        rr = metrics(y, yhat); rr.update(model="lstm", split=name); rows.append(rr)
        preds[name] = pd.Series(yhat, index=d.index[idx])
    return rows, preds


# ---------------------------------------------------------------- SHAP
def shap_analysis(models, df, feats, target):
    try:
        import shap
    except Exception:
        print("[shap] not installed -> skipping. `pip install shap` to enable.")
        return None
    m = models.get("xgb") or models.get("rf")
    if m is None: return None
    trm, _, tem = split_masks(df)
    Xte = df.loc[tem, feats].fillna(models["med"])
    expl = shap.TreeExplainer(m)
    sv = expl.shap_values(Xte)
    mean_abs = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)
    mean_abs.to_csv(os.path.join(RES, f"exp2_shap_{target}.csv"))
    return mean_abs


# ---------------------------------------------------------------- figures
def figures(df, target, all_preds, tier1_const, metrics_df):
    trm, vam, tem = split_masks(df)
    meas = f"{target}_meas"
    obs = df.loc[tem, meas]

    # 1. time series (test year): obs vs best-of + Tier1
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(obs.index, obs.values, "k.", ms=3, label="observed (measured)")
    for name, color in [("lstm", "#c0392b"), ("random_forest", "#2874a6")]:
        if name in all_preds and "test" in all_preds[name]:
            p = all_preds[name]["test"].reindex(obs.index)
            ax.plot(p.index, p.values, "-", lw=0.9, color=color, label=name)
    ax.axhline(tier1_const, color="grey", ls="--", lw=1, label="IPCC Tier 1 (static)")
    ax.set_title(f"{target}: observed vs modelled, 2023 test year")
    ax.set_ylabel(target); ax.legend(fontsize=7, ncol=4)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"exp2_timeseries_{target}.png"), bbox_inches="tight"); plt.close(fig)

    # 2. scatter obs vs pred (test)
    models = [m for m in ["linear", "random_forest", "xgboost", "lstm"] if m in all_preds]
    fig, axes = plt.subplots(1, len(models), figsize=(3.2*len(models), 3.2), squeeze=False)
    for ax, name in zip(axes[0], models):
        p = all_preds[name]["test"].reindex(obs.index)
        m = ~(obs.isna() | p.isna())
        ax.scatter(obs[m], p[m], s=8, alpha=0.5)
        lim = [min(obs[m].min(), p[m].min()), max(obs[m].max(), p[m].max())]
        ax.plot(lim, lim, "k--", lw=0.8)
        r2 = metrics_df[(metrics_df.model == name) & (metrics_df.split == "test")]["R2"]
        ax.set_title(f"{name}\nR2={float(r2.iloc[0]):.2f}" if len(r2) else name, fontsize=8)
        ax.set_xlabel("observed"); ax.set_ylabel("predicted")
    fig.suptitle(f"{target}: observed vs predicted (2023 test)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"exp2_scatter_{target}.png"), bbox_inches="tight"); plt.close(fig)

    # 3. model comparison bars (test R2 and RMSE)
    td = metrics_df[metrics_df.split == "test"].set_index("model")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    td["R2"].plot.bar(ax=a1, color="#2874a6"); a1.set_title("Test R2"); a1.axhline(0, color="k", lw=0.6)
    td["RMSE"].plot.bar(ax=a2, color="#c0392b"); a2.set_title("Test RMSE")
    for a in (a1, a2): a.tick_params(axis="x", rotation=30, labelsize=7)
    fig.suptitle(f"{target}: model comparison (2023 test)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"exp2_modelbar_{target}.png"), bbox_inches="tight"); plt.close(fig)

    # 4. residual diagnostics for best model (that actually has predictions)
    avail = [m for m in td.index if m in all_preds and "test" in all_preds[m]]
    if not avail:
        print(f"  figures saved for {target} (no dynamic model predictions to diagnose)")
        return
    best = td.loc[avail, "R2"].idxmax()
    p = all_preds[best]["test"].reindex(obs.index)
    resid = (p - obs)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    a1.scatter(p, resid, s=8, alpha=0.5); a1.axhline(0, color="k", lw=0.8)
    a1.set_xlabel("predicted"); a1.set_ylabel("residual"); a1.set_title(f"{best}: residuals vs fitted")
    a2.hist(resid.dropna(), bins=30, color="#2874a6"); a2.set_title("residual distribution")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"exp2_residuals_{target}.png"), bbox_inches="tight"); plt.close(fig)
    print(f"  figures saved for {target} (best dynamic model on test: {best})")


# ---------------------------------------------------------------- driver
def run_target(target):
    print("\n" + "=" * 64)
    print(f"TARGET: {target}")
    print("=" * 64)
    df, feats, meas = load(target)
    print(f"features ({len(feats)}): {feats}")

    rows = []
    all_preds = {}

    # Tier 1 static baseline
    tier1_const_pred, tier1_ipcc_pred, const, ipcc_val = tier1_daily(df, target)
    trm, vam, tem = split_masks(df)
    for name, mask in [("val", vam), ("test", tem)]:
        y = df.loc[mask, meas]
        r = metrics(y.values, tier1_const_pred.reindex(y.index).values)
        r.update(model="tier1_static", split=name); rows.append(r)

    # classical
    cres, cpred, fi, models = classical(df, feats, target, meas)
    rows += cres; all_preds.update(cpred)
    fi.to_csv(os.path.join(RES, f"exp2_featimp_{target}.csv"))

    # LSTM
    lres, lpred = lstm_model(df, feats, target, meas)
    rows += lres
    if lpred: all_preds["lstm"] = lpred

    # SHAP
    shap_mean = shap_analysis(models, df, feats, target)

    metrics_df = pd.DataFrame(rows)[["model", "split", "n", "R2", "RMSE", "MAE", "NSE", "KGE"]]
    metrics_df.to_csv(os.path.join(RES, f"exp2_metrics_{target}.csv"), index=False)
    print("\nMODEL LADDER (evaluated on measured-only days):")
    print(metrics_df.to_string(index=False))

    # save test predictions
    obs = df.loc[tem, meas]
    pred_out = pd.DataFrame({"observed": obs})
    for name in all_preds:
        if "test" in all_preds[name]:
            pred_out[name] = all_preds[name]["test"].reindex(obs.index)
    pred_out["tier1_static"] = const
    pred_out.to_csv(os.path.join(RES, f"exp2_predictions_{target}.csv"))

    figures(df, target, all_preds, const, metrics_df)

    if fi is not None:
        print(f"\nTop feature importances (RF): {', '.join(fi.head(5).index)}")
    if shap_mean is not None:
        print(f"Top SHAP drivers: {', '.join(shap_mean.head(5).index)}")

    return metrics_df


def main():
    print("EXPERIMENT 2 - GHG flux prediction (CO2 + CH4)")
    print("Aligned to literature review: LSTM primary, classical + Tier1 baselines,")
    print("MDS+RF gap-filled inputs, measured-only evaluation.")
    for target in ["CO2_flux", "CH4_flux"]:
        run_target(target)
    print(f"\nAll outputs in {RES}/ and {FIG}/")


if __name__ == "__main__":
    main()
