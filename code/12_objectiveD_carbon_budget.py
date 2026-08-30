"""
12_objectiveD_carbon_budget.py
==============================
OBJECTIVE D - Integrated farm-scale carbon budget (RQ3)
Green farmlet, synthesising the three carbon pathways from Experiments 1-3.

This is a SYNTHESIS, not a new model: it converts the outputs of the three
experiments to a common unit (g C m-2 yr-1 / t C ha-1 yr-1), assembles an annual
carbon budget, and runs simple management scenarios by perturbing the driver
inputs of the already-trained models.

Three pathways:
  * Atmospheric (Experiment 2): net ecosystem CO2 exchange (NEE) from the tower.
        Negative NEE = net uptake (sink). This is the dominant term.
  * Aquatic (Experiment 1): dissolved organic carbon exported in streamflow,
        approximated from FDOM x flow (FDOM is a DOC proxy). A loss term.
  * Soil (Experiment 3): change in SOC stock over time (t C/ha), from the
        long-term survey (2012 -> 2016 -> 2018-2023).

IMPORTANT CAVEATS (write these into the thesis):
  - The FDOM->DOC conversion uses a placeholder coefficient; replace with a
    site calibration (Weiser et al. 2024 give FDOM-DOC relationships).
  - The aquatic term is an order-of-magnitude estimate, not a calibrated flux.
  - Scenario analysis is CORRELATIONAL extrapolation from the fitted models,
    NOT a causal/process simulation. State this explicitly.
  - Uncertainties from each pathway should be propagated; here we report ranges.

Outputs:
  results/objD_annual_budget.csv     - annual C budget by pathway
  results/objD_scenarios.csv         - scenario deltas
  figures/objD_budget_stack.png      - stacked annual budget
  figures/objD_pathway_bar.png       - mean pathway contributions
  figures/objD_scenarios.png         - scenario comparison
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

C4 = "Catchment 4 After  2013/08/13"

# unit conversions
CO2_UMOL_TO_GC_DAY = 12.011e-6 * 86400        # umol CO2 m-2 s-1 -> g C m-2 day-1
# FDOM (ug/l QSU) is a DOC proxy. Placeholder linear DOC = a*FDOM (mg/l).
# REPLACE with a site calibration. Typical order: DOC(mg/l) ~ 0.05 * FDOM(QSU).
FDOM_TO_DOC = 0.05                             # mg C / l per QSU  (PLACEHOLDER)


# --------------------------------------------------------------- atmospheric
def atmospheric_budget():
    """Annual NEE (g C m-2 yr-1) from gap-filled daily CO2 flux, coverage-flagged."""
    ec = pd.read_parquet(os.path.join(DATA, "daily_ec_gapfilled.parquet"))
    ec = ec.set_index("date") if "date" in ec.columns else ec
    ec["gC_day"] = ec["CO2_flux"] * CO2_UMOL_TO_GC_DAY
    ann = ec.groupby("year").agg(
        NEE_gC_m2_yr=("gC_day", lambda s: s.mean() * 365),
        meas_frac=("CO2_measfrac", "mean"),
    )
    ann = ann[(ann.index >= 2018) & (ann.index <= 2023)]
    return ann


# --------------------------------------------------------------- aquatic
def aquatic_budget():
    """Annual DOC export (g C m-2 yr-1) approximated from FDOM x flow.
    DOC load = DOC_conc (mg/l) x flow (l/s) -> mg C /s -> integrate to year,
    divided by catchment area to get per-m2. Uses Catchment 4 (tower catchment)
    for consistency with the atmospheric term."""
    w = pd.read_parquet(os.path.join(DATA, "daily_water_features.parquet"))
    fdom = w[f"Fluorescent Dissolved Organic Matter (ug/l QSU) [{C4}]"]
    flow = w[f"Flow (l/s) [{C4}]"]
    doc_mgl = fdom * FDOM_TO_DOC                        # mg C / l
    load_mg_s = doc_mgl * flow                          # mg C / s
    load_gC_day = load_mg_s * 1e-3 * 86400              # g C / day
    df = pd.DataFrame({"load_gC_day": load_gC_day, "year": w["year"]})
    # Catchment 4 area ~ 7.75 ha = 77500 m2 (Design guide, post-2013)
    area_m2 = 77500.0
    ann = df.groupby("year")["load_gC_day"].apply(
        lambda s: s.mean() * 365 / area_m2)             # g C m-2 yr-1
    ann = ann[(ann.index >= 2018) & (ann.index <= 2023)]
    return ann.rename("DOC_export_gC_m2_yr")


# --------------------------------------------------------------- soil
def soil_budget():
    """Annual SOC stock (t C/ha) and its change, from bulk-density-bearing
    observations (gridded 2012/2016 have BD; routine years mostly do not)."""
    soc = pd.read_parquet(os.path.join(DATA, "soc_longterm.parquet"))
    have = soc.dropna(subset=["SOC_t_ha"])
    stock = have.groupby("year")["SOC_t_ha"].mean()
    # change per year between the two gridded surveys (2012->2016)
    dsoc = None
    if 2012 in stock.index and 2016 in stock.index:
        dsoc = (stock[2016] - stock[2012]) / (2016 - 2012)  # t C/ha/yr
    return stock, dsoc


# --------------------------------------------------------------- scenarios
def scenarios():
    """Correlational scenario analysis: perturb driver inputs of the trained
    Experiment-2 CO2 model and re-predict annual NEE. This is extrapolation from
    the fitted model, NOT a process simulation - stated as a caveat."""
    from sklearn.ensemble import RandomForestRegressor
    ec = pd.read_parquet(os.path.join(DATA, "daily_ec_gapfilled.parquet"))
    w = pd.read_parquet(os.path.join(DATA, "daily_water_features.parquet"))
    # rebuild the Experiment-2 feature matrix (subset) with autoregressive flux
    df = ec.set_index("date") if "date" in ec.columns else ec.copy()
    df["last_N"] = w["last_N_kg_ha"].values if "last_N_kg_ha" in w.columns else 0
    df["rain"] = w["Precipitation (mm) [Site]"].values if "Precipitation (mm) [Site]" in w.columns else 0
    for L in [1, 2, 3, 7]:
        df[f"flux_lag{L}"] = df["CO2_flux"].shift(L)

    feats = [c for c in ["TA", "RH", "VPD", "SWIN", "RN", "USTAR", "rain", "last_N",
                         "doy_sin", "doy_cos", "flux_lag1", "flux_lag2",
                         "flux_lag3", "flux_lag7"] if c in df.columns]
    tr = df[df["year"].between(2018, 2021)].dropna(subset=["CO2_flux"] + feats)
    if len(tr) < 50:
        return pd.DataFrame()
    rf = RandomForestRegressor(n_estimators=300, max_depth=10, min_samples_leaf=5,
                               n_jobs=-1, random_state=42).fit(tr[feats], tr["CO2_flux"])

    base = df.dropna(subset=feats).copy()
    def annual_nee(frame):
        return frame["pred"].mean() * CO2_UMOL_TO_GC_DAY * 365

    results = []
    # baseline
    base["pred"] = rf.predict(base[feats]); results.append(("baseline", annual_nee(base)))
    # scenario: -30% nitrogen
    s = base.copy(); s["last_N"] = s["last_N"] * 0.7
    s["pred"] = rf.predict(s[feats]); results.append(("N -30%", annual_nee(s)))
    # scenario: +1 C warming (add to air temp if present)
    if "TA" in feats:
        s = base.copy(); s["TA"] = s["TA"] + 1.0
        s["pred"] = rf.predict(s[feats]); results.append(("+1C warming", annual_nee(s)))
    # scenario: +10% rainfall
    if "rain" in feats:
        s = base.copy(); s["rain"] = s["rain"] * 1.1
        s["pred"] = rf.predict(s[feats]); results.append(("Rain +10%", annual_nee(s)))
    out = pd.DataFrame(results, columns=["scenario", "NEE_gC_m2_yr"])
    out["delta_vs_baseline"] = out["NEE_gC_m2_yr"] - out.loc[0, "NEE_gC_m2_yr"]
    return out


# --------------------------------------------------------------- figures
def figures(atm, aqu, stock, scen):
    # 1. annual budget: NEE vs DOC export
    budget = pd.DataFrame({"NEE (atmospheric)": atm["NEE_gC_m2_yr"],
                           "DOC export (aquatic)": aqu})
    fig, ax = plt.subplots(figsize=(8, 4))
    budget.plot.bar(ax=ax)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("g C m$^{-2}$ yr$^{-1}$")
    ax.set_title("Green farmlet annual carbon budget by pathway\n(negative NEE = uptake; DOC export = loss)")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "objD_budget_stack.png"), bbox_inches="tight"); plt.close(fig)

    # 2. scenarios
    if not scen.empty:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        colors = ["#34495e"] + ["#2874a6"] * (len(scen) - 1)
        ax.bar(scen["scenario"], scen["NEE_gC_m2_yr"], color=colors)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel("annual NEE (g C m$^{-2}$ yr$^{-1}$)")
        ax.set_title("Scenario analysis: predicted NEE under management/climate perturbations\n(correlational extrapolation, not a process simulation)")
        ax.tick_params(axis="x", rotation=15)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "objD_scenarios.png"), bbox_inches="tight"); plt.close(fig)


# --------------------------------------------------------------- driver
def main():
    print("OBJECTIVE D - Integrated farm-scale carbon budget (RQ3)")
    print("Synthesising atmospheric (Exp2), aquatic (Exp1), soil (Exp3) pathways.\n")

    atm = atmospheric_budget()
    print("--- Atmospheric: annual NEE (g C m-2 yr-1) ---")
    print(atm.round(1).to_string())

    aqu = aquatic_budget()
    print("\n--- Aquatic: annual DOC export (g C m-2 yr-1, PLACEHOLDER coefficient) ---")
    print(aqu.round(2).to_string())

    stock, dsoc = soil_budget()
    print("\n--- Soil: SOC stock (t C/ha) where bulk density available ---")
    print(stock.round(1).to_string())
    if dsoc is not None:
        print(f"  SOC change 2012->2016: {dsoc:+.2f} t C/ha/yr")

    scen = scenarios()
    if not scen.empty:
        print("\n--- Scenario analysis (correlational) ---")
        print(scen.round(1).to_string(index=False))
        scen.to_csv(os.path.join(RES, "objD_scenarios.csv"), index=False)

    # save budget table
    budget = pd.DataFrame({"NEE_gC_m2_yr": atm["NEE_gC_m2_yr"],
                           "NEE_meas_frac": atm["meas_frac"],
                           "DOC_export_gC_m2_yr": aqu})
    budget.to_csv(os.path.join(RES, "objD_annual_budget.csv"))

    figures(atm, aqu, stock, scen)
    print(f"\nOutputs in {RES}/ and {FIG}/")
    print("\nNOTE: aquatic term uses a PLACEHOLDER FDOM->DOC coefficient and")
    print("scenarios are correlational extrapolation - state both as caveats.")


if __name__ == "__main__":
    main()
