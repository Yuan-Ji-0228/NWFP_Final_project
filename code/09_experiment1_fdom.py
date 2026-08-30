"""
09_experiment1_fdom.py
======================
EXPERIMENT 1 - Aquatic carbon: FDOM prediction (Objective A / RQ1)
Green farmlet catchment flumes, 2018-2023.

FRAMING (agreed with supervisor):
    FDOM has no data in 2022 and only ~25% in 2023, so a fixed 2022-val / 2023-
    test split is not viable. Experiment 1 is therefore framed as a SOFT-SENSOR /
    sensor-gap-filling problem: reconstruct daily FDOM (a proxy for dissolved
    organic carbon lost to water) from cheap, continuously-measured co-variables
    (flow, turbidity, water temperature, meteorology, antecedent moisture),
    evaluated with BLOCKED, expanding-window cross-validation over 2018-2021.
    The trained model is then used to RECONSTRUCT FDOM across the 2022 sensor
    outage as a demonstration of the soft-sensor use case.

Methodology basis (literature review):
    * Weiser et al. 2024 [8]: FDOM -> DOC estimable from ancillary water-quality
      variables (turbidity, temperature) with ML; relationship can shift with
      storms/season -> temporal model (LSTM) justified.
    * Hamrani et al. 2020 [1]: LSTM for environmental flux prediction.
    * Model ladder incl. classical baselines and LSTM, per RQ1.

Metrics: R2, RMSE, MAE (RQ1) + NSE, KGE.
Evaluation: on MEASURED FDOM only.

Targets: per-catchment FDOM. Catchments with enough FDOM coverage are modelled;
low-coverage catchments (12, 13) are skipped automatically.

Dependencies: pandas numpy scikit-learn xgboost (torch optional for LSTM,
shap optional for feature attribution).

Run (PowerShell):
    $env:NWFP_OUT="../data"; $env:NWFP_RES="../results"; $env:NWFP_FIG="../figures"; python 09_experiment1_fdom.py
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

# Green farmlet catchments. Suffix differs for C4.
CATCHMENTS = {
    "C4": "Catchment 4 After  2013/08/13",
    "C5": "Catchment 5",
    "C6": "Catchment 6",
    "C12": "Catchment 12",
    "C13": "Catchment 13",
}
MIN_COVERAGE = 0.15     # skip a catchment if FDOM coverage below this
MIN_TEST_N = 20         # skip evaluation split if fewer measured points

LSTM_SEQ = 30
LSTM_EPOCHS = 150
LSTM_HIDDEN = 64


# --------------------------------------------------------------- metrics
def _clean(y, p):
    m = ~(np.isnan(y) | np.isnan(p)); return y[m], p[m]

def nse(y, p): y, p = _clean(y, p); return 1 - np.sum((y-p)**2)/np.sum((y-y.mean())**2) if len(y) else np.nan
def kge(y, p):
    y, p = _clean(y, p)
    if len(y) < 3 or np.std(y) == 0: return np.nan
    r = np.corrcoef(y, p)[0, 1]
    return 1 - np.sqrt((r-1)**2 + (np.std(p)/np.std(y)-1)**2 + (p.mean()/y.mean()-1)**2)

def metrics(y, p):
    y, p = _clean(np.asarray(y, float), np.asarray(p, float))
    if len(y) < 3:
        return dict(n=len(y), R2=np.nan, RMSE=np.nan, MAE=np.nan, NSE=np.nan, KGE=np.nan)
    e = p - y; ss = np.sum((y-y.mean())**2)
    return dict(n=int(len(y)), R2=float(1-np.sum(e**2)/ss) if ss > 0 else np.nan,
                RMSE=float(np.sqrt(np.mean(e**2))), MAE=float(np.mean(np.abs(e))),
                NSE=float(nse(y, p)), KGE=float(kge(y, p)))


# --------------------------------------------------------------- features
def build(cat_key):
    """Build the design matrix for one catchment's FDOM soft-sensor."""
    w = pd.read_parquet(os.path.join(DATA, "daily_water_features.parquet"))
    suffix = CATCHMENTS[cat_key]
    fdom = f"Fluorescent Dissolved Organic Matter (ug/l QSU) [{suffix}]"
    if fdom not in w.columns:
        return None, None, None

    # co-located, continuously-measured predictors for THIS catchment
    same_cat = {
        "flow": f"Flow (l/s) [{suffix}]",
        "turb": f"Turbidity (FNU) [{suffix}]",
        "wtemp": f"Water Temperature Flow-cell (oC) [{suffix}]",
        "cond": f"Conductivity (uS/cm) [{suffix}]",
        "do": f"Dissolved Oxygen (%) [{suffix}]",
        "ph": f"pH [{suffix}]",
        "nox": f"Nitrite and Nitrate (mg/l) [{suffix}]",
    }
    # site-level meteorology + antecedent moisture (shared)
    shared = {
        "rain": "Precipitation (mm) [Site]",
        "airT": "Air Temperature (oC) [Site]",
        "solar": "Solar Radiation (W/m2) [Site]",
        "rh": "Relative Humidity (% RH) [Site]",
        "API": "API",
    }
    cols = {}
    for name, col in {**same_cat, **shared}.items():
        if col in w.columns:
            cols[name] = w[col]
    df = pd.DataFrame(cols, index=w.index)
    df["FDOM"] = w[fdom]

    # add lags/rolls of the key hydrological drivers (turbidity, flow)
    for base in ["turb", "flow", "rain"]:
        if base in df.columns:
            for L in [1, 2, 3, 7]:
                df[f"{base}_lag{L}"] = df[base].shift(L)
            for R in [7, 14]:
                df[f"{base}_roll{R}"] = df[base].shift(1).rolling(R, min_periods=max(1, R//2)).mean()

    # cyclical day-of-year
    doy = df.index.dayofyear
    df["doy_sin"] = np.sin(2*np.pi*doy/365.25)
    df["doy_cos"] = np.cos(2*np.pi*doy/365.25)
    df["year"] = df.index.year

    feats = [c for c in df.columns if c not in ("FDOM", "year")
             and df[c].notna().mean() > 0.4]
    return df, feats, fdom


# --------------------------------------------------------------- blocked CV
def blocked_cv_folds():
    """Expanding-window blocked CV over 2018-2021."""
    return [([2018], 2019), ([2018, 2019], 2020), ([2018, 2019, 2020], 2021)]


def impute_fit(train_X):
    return train_X.median()


def eval_classical_blockcv(df, feats):
    """Run the model ladder under blocked CV; return per-fold and mean metrics."""
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestRegressor
    try:
        from xgboost import XGBRegressor; have_xgb = True
    except Exception:
        have_xgb = False

    models = {"linear": None, "random_forest": None}
    if have_xgb:
        models["xgboost"] = None
    rows = []

    for train_years, val_year in blocked_cv_folds():
        trm = df["year"].isin(train_years) & df["FDOM"].notna()
        vam = (df["year"] == val_year) & df["FDOM"].notna()
        if trm.sum() < 30 or vam.sum() < MIN_TEST_N:
            continue
        Xtr, ytr = df.loc[trm, feats], df.loc[trm, "FDOM"]
        Xva, yva = df.loc[vam, feats], df.loc[vam, "FDOM"]
        med = impute_fit(Xtr)
        Xtr_i, Xva_i = Xtr.fillna(med), Xva.fillna(med)

        # persistence baseline (yesterday's FDOM)
        persist = df["FDOM"].shift(1).loc[vam]
        r = metrics(yva.values, persist.values); r.update(model="persistence", val_year=val_year); rows.append(r)

        sc = StandardScaler().fit(Xtr_i)
        lin = LinearRegression().fit(sc.transform(Xtr_i), ytr)
        r = metrics(yva.values, lin.predict(sc.transform(Xva_i))); r.update(model="linear", val_year=val_year); rows.append(r)

        rf = RandomForestRegressor(n_estimators=400, max_depth=12, min_samples_leaf=5,
                                   n_jobs=-1, random_state=SEED).fit(Xtr_i, ytr)
        r = metrics(yva.values, rf.predict(Xva_i)); r.update(model="random_forest", val_year=val_year); rows.append(r)

        if have_xgb:
            xgb = XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.03,
                               subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                               random_state=SEED).fit(Xtr_i, ytr)
            r = metrics(yva.values, xgb.predict(Xva_i)); r.update(model="xgboost", val_year=val_year); rows.append(r)

    return pd.DataFrame(rows)


def lstm_blockcv(df, feats):
    """LSTM under the same blocked CV. Requires torch; returns per-fold metrics."""
    try:
        import torch, torch.nn as nn
    except Exception:
        print("  [lstm] torch not installed - skipping LSTM")
        return pd.DataFrame()
    torch.manual_seed(SEED); np.random.seed(SEED)
    rows = []

    class Net(nn.Module):
        def __init__(s, nf, h):
            super().__init__()
            s.l = nn.LSTM(nf, h, batch_first=True, num_layers=2, dropout=0.2)
            s.h = nn.Sequential(nn.Linear(h, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, 1))
        def forward(s, x):
            o, _ = s.l(x); return s.h(o[:, -1, :]).squeeze(-1)

    for train_years, val_year in blocked_cv_folds():
        d = df.copy()
        trmask = d["year"].isin(train_years)
        med = d.loc[trmask, feats].median()
        d[feats] = d[feats].fillna(med)
        mu, sd = d.loc[trmask, feats].mean(), d.loc[trmask, feats].std().replace(0, 1)
        d[feats] = (d[feats] - mu) / sd
        F = d[feats].values.astype("float32")
        Y = d["FDOM"].values.astype("float32")
        yrs = d["year"].values

        def seqs(years):
            Xs, ys = [], []
            for t in range(LSTM_SEQ, len(d)):
                if yrs[t] not in years: continue
                if np.isnan(Y[t]): continue
                win = F[t-LSTM_SEQ:t]
                if np.isnan(win).any(): continue
                Xs.append(win); ys.append(Y[t])
            return np.array(Xs), np.array(ys)

        Xtr, ytr = seqs(train_years)
        Xva, yva = seqs([val_year])
        if len(Xtr) < 40 or len(Xva) < MIN_TEST_N:
            continue
        net = Net(len(feats), LSTM_HIDDEN)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        lf = nn.SmoothL1Loss()
        Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr)
        best = (1e18, None); n = len(Xtr_t); bs = 64
        for ep in range(LSTM_EPOCHS):
            net.train(); perm = torch.randperm(n)
            for i in range(0, n, bs):
                b = perm[i:i+bs]; opt.zero_grad()
                lf(net(Xtr_t[b]), ytr_t[b]).backward(); opt.step()
            net.eval()
            with torch.no_grad(): vp = net(torch.tensor(Xva)).numpy()
            vl = np.mean((vp - yva)**2)
            if vl < best[0]: best = (vl, {k: v.clone() for k, v in net.state_dict().items()})
        if best[1]: net.load_state_dict(best[1])
        net.eval()
        with torch.no_grad(): yhat = net(torch.tensor(Xva)).numpy()
        r = metrics(yva, yhat); r.update(model="lstm", val_year=val_year); rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------- 2022 reconstruction demo
def reconstruct_2022(df, feats, cat_key):
    """Train on all measured FDOM (2018-2021), reconstruct 2022 (sensor outage)."""
    from sklearn.ensemble import RandomForestRegressor
    trm = df["year"].isin([2018, 2019, 2020, 2021]) & df["FDOM"].notna()
    if trm.sum() < 50:
        return
    med = df.loc[trm, feats].median()
    rf = RandomForestRegressor(n_estimators=500, max_depth=12, min_samples_leaf=5,
                               n_jobs=-1, random_state=SEED)
    rf.fit(df.loc[trm, feats].fillna(med), df.loc[trm, "FDOM"])
    d2022 = df[df["year"] == 2022]
    if len(d2022) == 0:
        return
    # need the co-variables present in 2022 (they are; only FDOM sensor was down)
    pred = pd.Series(rf.predict(d2022[feats].fillna(med)), index=d2022.index)
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.plot(pred.index, pred.values, "-", color="#1a5e3a", lw=1,
            label="reconstructed FDOM (soft-sensor)")
    # show measured FDOM from adjacent years for context
    meas = df["FDOM"].dropna()
    ax.plot(meas.index, meas.values, ".", color="grey", ms=2, alpha=0.4,
            label="measured FDOM (other years)")
    ax.axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2023-01-01"),
               color="orange", alpha=0.08)
    ax.set_xlim(pd.Timestamp("2020-06-01"), pd.Timestamp("2023-06-01"))
    ax.set_title(f"{cat_key}: FDOM reconstruction across the 2022 sensor outage (shaded)")
    ax.set_ylabel("FDOM (ug/l QSU)"); ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"exp1_reconstruct2022_{cat_key}.png"), bbox_inches="tight")
    plt.close(fig)
    pred.to_frame("FDOM_reconstructed_2022").to_csv(
        os.path.join(RES, f"exp1_reconstruct2022_{cat_key}.csv"))


# --------------------------------------------------------------- figures
def fig_blockcv(cv_all, cat_key):
    """Bar of mean val R2 per model across blocked-CV folds."""
    if cv_all.empty:
        return
    mean = cv_all.groupby("model")["R2"].mean().reindex(
        ["persistence", "linear", "random_forest", "xgboost", "lstm"]).dropna()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    mean.plot.bar(ax=ax, color="#2874a6"); ax.axhline(0, color="k", lw=0.6)
    ax.set_title(f"{cat_key}: mean blocked-CV R2 (2018-2021)"); ax.set_ylabel("R2")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"exp1_blockcv_{cat_key}.png"), bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------- driver
def run_catchment(cat_key):
    df, feats, fdom_col = build(cat_key)
    if df is None:
        print(f"{cat_key}: FDOM column not found - skip"); return None
    cov = df["FDOM"].notna().mean()
    print(f"\n{'='*60}\n{cat_key}: FDOM coverage {100*cov:.0f}%, {len(feats)} features")
    if cov < MIN_COVERAGE:
        print(f"  coverage below {MIN_COVERAGE:.0%} - skipping modelling"); return None

    cv_classical = eval_classical_blockcv(df, feats)
    cv_lstm = lstm_blockcv(df, feats)
    cv_all = pd.concat([cv_classical, cv_lstm], ignore_index=True) if not cv_lstm.empty else cv_classical

    if cv_all.empty:
        print("  not enough data for blocked CV"); return None

    # mean across folds
    summary = cv_all.groupby("model")[["R2", "RMSE", "MAE", "NSE", "KGE"]].mean().round(3)
    summary["n_folds"] = cv_all.groupby("model").size()
    print(summary.to_string())
    cv_all.to_csv(os.path.join(RES, f"exp1_blockcv_{cat_key}.csv"), index=False)

    fig_blockcv(cv_all, cat_key)
    reconstruct_2022(df, feats, cat_key)
    print(f"  figures + reconstruction saved for {cat_key}")
    best = summary["R2"].idxmax()
    return dict(catchment=cat_key, best_model=best, best_R2=float(summary["R2"].max()))


def main():
    print("EXPERIMENT 1 - FDOM soft-sensor (Objective A / RQ1)")
    print("Framing: reconstruct FDOM from co-variables; blocked CV over 2018-2021;")
    print("demonstrate 2022 sensor-outage reconstruction. Evaluated on measured FDOM only.")
    results = []
    for cat_key in CATCHMENTS:
        r = run_catchment(cat_key)
        if r: results.append(r)
    if results:
        summ = pd.DataFrame(results)
        summ.to_csv(os.path.join(RES, "exp1_summary.csv"), index=False)
        print(f"\n{'='*60}\nSUMMARY across catchments:")
        print(summ.to_string(index=False))
    print(f"\nOutputs in {RES}/ and {FIG}/")


if __name__ == "__main__":
    main()
