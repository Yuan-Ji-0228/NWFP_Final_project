"""
11_experiment3_soc.py
=====================
EXPERIMENT 3 - Soil organic carbon driver attribution (Objective C / RQ2)
Green farmlet, 2012-2023.

FRAMING (agreed with supervisor; small-sample reality):
    With ~400 SOC observations across 7 permanent-pasture fields, and little
    management variation on the Green farmlet (it stayed permanent pasture
    throughout), Experiment 3 is a DRIVER-ATTRIBUTION study, not a high-accuracy
    predictor. The question (RQ2) is: under stable permanent-pasture management,
    what drives SOC variation - management, climate/season, or spatial (terrain/
    soil) factors?

Method (literature review + Segura et al. 2024 as the direct comparator):
    * Models   : XGBoost (primary) and random forest, vs a linear baseline.
    * Explain  : SHAP for per-observation driver attribution + global ranking,
                 with bootstrap stability of the ranking (small-sample honesty).
    * Validate : Leave-One-Year-Out (LOYO) cross-validation.
    * Compare  : SHAP feature ranking vs the GAM findings of Segura et al. 2024
                 (management, temperature, soil unit, aspect were their top
                 predictors) - agreement validates the ML approach; differences
                 are attributable to ML capturing non-linear interactions.
    * Note the two sampling designs (gridded 2012/2016 vs routine 2018-2023);
      `sampling_design` is included as a covariate so the model can absorb the
      design difference rather than confounding it with year.

Metrics: R2, RMSE, MAE under LOYO (reported honestly - expected modest).

Dependencies: pandas numpy scikit-learn xgboost shap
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

TARGET = "SOC_pct"      # or "SOC_t_ha" (only where bulk density exists)


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = ~(np.isnan(y) | np.isnan(p)); y, p = y[m], p[m]
    if len(y) < 3:
        return dict(n=len(y), R2=np.nan, RMSE=np.nan, MAE=np.nan)
    e = p - y; ss = np.sum((y - y.mean())**2)
    return dict(n=int(len(y)), R2=float(1 - np.sum(e**2)/ss) if ss > 0 else np.nan,
                RMSE=float(np.sqrt(np.mean(e**2))), MAE=float(np.mean(np.abs(e))))


# --------------------------------------------------------------- features
def build():
    soc = pd.read_parquet(os.path.join(DATA, "soc_longterm.parquet"))

    # attach management features from the field-event log, aggregated per
    # field-year (fertiliser N applied that year, grazing days, etc.)
    ev_path = os.path.join(DATA, "field_events.parquet")
    if os.path.exists(ev_path):
        ev = pd.read_parquet(ev_path)
        if "Event_Date" in ev.columns:
            ev["year"] = pd.to_datetime(ev["Event_Date"], errors="coerce").dt.year
            # normalise field names to match SOC
            def nf(s):
                s = str(s)
                for f in ["Bottom Burrows", "Orchard Dean North", "Orchard Dean South",
                          "Longlands South", "Dairy North", "Golden Rove", "Burrows"]:
                    if f in s:
                        return f
                return None
            fld_col = next((c for c in ev.columns if c.lower() in ("field", "field_name")), None)
            if fld_col and "N_kg_ha" in ev.columns:
                ev["Field"] = ev[fld_col].apply(nf)
                fert = (ev.dropna(subset=["Field", "year"])
                          .groupby(["Field", "year"])["N_kg_ha"].sum().reset_index()
                          .rename(columns={"N_kg_ha": "N_applied_year"}))
                soc = soc.merge(fert, on=["Field", "year"], how="left")
    if "N_applied_year" not in soc.columns:
        soc["N_applied_year"] = np.nan
    soc["N_applied_year"] = soc["N_applied_year"].fillna(0)

    # spatial features from coordinates (centre + relative position within field)
    soc["easting_rel"] = soc.groupby("Field")["Easting"].transform(lambda s: s - s.mean())
    soc["northing_rel"] = soc.groupby("Field")["Northing"].transform(lambda s: s - s.mean())

    # cyclical? SOC is annual so use year as numeric trend + design flag
    soc["year_c"] = soc["year"] - soc["year"].min()
    soc["is_gridded"] = (soc["sampling_design"] == "gridded").astype(int)

    # one-hot field (spatial/soil identity proxy) and one-hot for soil chem
    field_dummies = pd.get_dummies(soc["Field"], prefix="fld")
    soc = pd.concat([soc, field_dummies], axis=1)

    # IMPORTANT: exclude SOM_pct and TN_pct as predictors. They are essentially
    # alternative measurements of soil carbon (SOM ~ SOC x 1.72; TN correlates
    # with SOC at r=0.96 on this platform), so using them to "predict" SOC is
    # circular and scientifically meaningless. Segura et al. (2024) excluded TN
    # for exactly this reason. We keep only genuine DRIVERS: management, spatial
    # (terrain/soil identity), temporal, pH, and sampling design.
    feats = ["year_c", "is_gridded", "N_applied_year",
             "easting_rel", "northing_rel", "pH"]
    feats = [f for f in feats if f in soc.columns and soc[f].notna().mean() > 0.3]
    feats += list(field_dummies.columns)   # field identity (soil/terrain proxy)
    return soc, feats


# --------------------------------------------------------------- LOYO CV
def loyo(soc, feats, target):
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor
    try:
        from xgboost import XGBRegressor; have = True
    except Exception:
        have = False

    years = sorted(soc["year"].unique())
    rows = []
    for ho in years:
        tr = soc[soc["year"] != ho]
        te = soc[soc["year"] == ho]
        ytr, yte = tr[target], te[target]
        keep = ytr.notna()
        Xtr = tr.loc[keep, feats].fillna(tr[feats].median())
        ytr = ytr[keep]
        Xte = te[feats].fillna(tr[feats].median())
        if len(Xtr) < 30 or te[target].notna().sum() < 10:
            continue

        lin = LinearRegression().fit(Xtr, ytr)
        r = metrics(yte.values, lin.predict(Xte)); r.update(model="linear", holdout_year=ho); rows.append(r)

        rf = RandomForestRegressor(n_estimators=400, max_depth=8, min_samples_leaf=5,
                                   n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
        r = metrics(yte.values, rf.predict(Xte)); r.update(model="random_forest", holdout_year=ho); rows.append(r)

        if have:
            xgb = XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.03,
                               subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                               random_state=SEED).fit(Xtr, ytr)
            r = metrics(yte.values, xgb.predict(Xte)); r.update(model="xgboost", holdout_year=ho); rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------- SHAP + bootstrap
def shap_attribution(soc, feats, target, n_boot=100):
    try:
        from xgboost import XGBRegressor
        import shap
    except Exception:
        print("[shap] xgboost/shap not installed - skipping attribution")
        return None, None

    X = soc[feats].fillna(soc[feats].median())
    y = soc[target]
    keep = y.notna(); X, y = X[keep], y[keep]

    model = XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.03,
                         subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                         random_state=SEED).fit(X, y)
    expl = shap.TreeExplainer(model)
    sv = expl.shap_values(X)
    mean_abs = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)
    mean_abs.to_csv(os.path.join(RES, "exp3_shap_meanabs.csv"))

    # bootstrap stability of the top-feature ranking
    rng = np.random.default_rng(SEED)
    ranks = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        Xi, yi = X.iloc[idx], y.iloc[idx]
        m = XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.03,
                         subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                         random_state=int(rng.integers(1e6))).fit(Xi, yi)
        s = np.abs(shap.TreeExplainer(m).shap_values(Xi)).mean(0)
        ranks.append(pd.Series(s, index=feats).rank(ascending=False))
    rank_df = pd.DataFrame(ranks)
    rank_stability = rank_df.agg(["mean", "std"]).T.sort_values("mean")
    rank_stability.columns = ["mean_rank", "std_rank"]
    rank_stability.to_csv(os.path.join(RES, "exp3_shap_stability.csv"))

    # beeswarm figure
    try:
        plt.figure()
        shap.summary_plot(sv, X, show=False, max_display=12)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG, "exp3_shap_beeswarm.png"), bbox_inches="tight")
        plt.close()
    except Exception as e:
        print("  [shap] beeswarm plot failed:", e)

    return mean_abs, rank_stability


# --------------------------------------------------------------- figures
def fig_loyo(cv, target):
    if cv.empty: return
    mean = cv.groupby("model")[["R2", "RMSE", "MAE"]].mean()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    mean["R2"].plot.bar(ax=ax, color="#8e44ad"); ax.axhline(0, color="k", lw=0.6)
    ax.set_title(f"Experiment 3: mean Leave-One-Year-Out R2 ({target})")
    ax.set_ylabel("R2"); ax.tick_params(axis="x", rotation=15)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp3_loyo_R2.png"), bbox_inches="tight")
    plt.close(fig)


def fig_shap_bar(mean_abs):
    if mean_abs is None: return
    top = mean_abs.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(6, 4))
    top.plot.barh(ax=ax, color="#16a085")
    ax.set_title("Experiment 3: SHAP global importance (top drivers of SOC)")
    ax.set_xlabel("mean |SHAP value|")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp3_shap_bar.png"), bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------- driver
def main():
    print("EXPERIMENT 3 - SOC driver attribution (Objective C / RQ2)")
    print("Green farmlet, 2012-2023. XGBoost + SHAP, LOYO CV, vs Segura et al. 2024.\n")
    soc, feats = build()
    print(f"observations: {len(soc)}, features: {len(feats)}")
    print(f"target = {TARGET}, valid = {soc[TARGET].notna().sum()}")

    print("\n--- Leave-One-Year-Out CV ---")
    cv = loyo(soc, feats, TARGET)
    if not cv.empty:
        summary = cv.groupby("model")[["R2", "RMSE", "MAE"]].mean().round(3)
        print(summary.to_string())
        cv.to_csv(os.path.join(RES, "exp3_loyo.csv"), index=False)
        fig_loyo(cv, TARGET)

    print("\n--- SHAP driver attribution + bootstrap stability ---")
    mean_abs, stability = shap_attribution(soc, feats, TARGET)
    if mean_abs is not None:
        print("Top SHAP drivers of SOC:")
        print(mean_abs.head(8).round(3).to_string())
        print("\nRank stability (lower mean_rank = more important; low std = stable):")
        print(stability.head(8).round(2).to_string())
        fig_shap_bar(mean_abs)

    print(f"\nComparison note: Segura et al. (2024) found management, temperature,")
    print(f"soil unit and aspect as top GAM predictors on the same platform.")
    print(f"Compare the SHAP ranking above; agreement validates the ML approach.")
    print(f"\nOutputs in {RES}/ and {FIG}/")


if __name__ == "__main__":
    main()
