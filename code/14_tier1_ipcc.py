"""
14_tier1_ipcc.py
================
Replaces the placeholder Tier 1 constant with the guidelines-consistent
IPCC 2019 Refinement estimator for Grassland Remaining Grassland.

SOURCE (verified against the published chapter):
  IPCC (2019). 2019 Refinement to the 2006 IPCC Guidelines for National
  Greenhouse Gas Inventories, Volume 4 (AFOLU), *Chapter 6: Grassland*.
  NOTE: Chapter 11 is N2O from managed soils and CO2 from lime/urea - it is
  NOT the grassland soil carbon chapter. Earlier project notes cited Ch. 11
  in error.

METHOD (Ch. 6, s6.2.3; Eq. 2.25 of Ch. 2):
    SOC          = SOC_REF * F_LU * F_MG * F_I
    dC_mineral   = (SOC_0 - SOC_(0-T)) / D          with D = 20 years
  Depth basis   : 0-30 cm.  Reference stocks: Ch. 2, Table 2.3.

TABLE 6.2 (UPDATED) factors used here:
    F_LU  all permanent grassland, nominal condition        1.00
    F_MG  nominally managed (non-degraded)                  1.00
    F_MG  high intensity grazing                            0.90  (+/- 8%)
    F_MG  severely degraded                                 0.70  (+/-40%)
    F_MG  improved grassland, temperate/boreal              1.14  (+/-11%)
    F_I   medium input (improved grassland only)            1.00
    F_I   high input   (improved grassland only)            1.11  (+/- 7%)

THE KEY POINT
    The Green farmlet is permanent pasture with NO management change over the
    study period. Whatever management class is chosen, the SAME class applies
    at both ends of every inventory period, so the bracket
    (F_LU*F_MG*F_I |_end  -  F_LU*F_MG*F_I |_start) is exactly zero and
        dC_mineral = 0
    INDEPENDENTLY of SOC_REF. Tier 1's answer for this farm is exactly zero
    net soil carbon change, and - since Tier 1 also assumes zero biomass and
    zero dead-organic-matter stock change for Grassland Remaining Grassland
    (Ch. 6, s6.2.1-6.2.2, "no refinement") - exactly zero net ecosystem CO2
    exchange.

Outputs:
  results/exp2_tier1_ipcc_metrics.csv
  results/tier1_soc_comparison.csv
  figures/exp2_tier1_ipcc.png
"""
import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _exp2_common import (load, split_masks, metrics, DATA, RES, FIG,
                          CO2_UMOL_TO_GC_DAY, CH4_NMOL_TO_GC_DAY)

os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 130})

D_YEARS = 20.0
F = {  # Table 6.2 (Updated)
    "nominal":            dict(F_LU=1.00, F_MG=1.00, F_I=1.00, err=None),
    "high_intensity":     dict(F_LU=1.00, F_MG=0.90, F_I=1.00, err=0.08),
    "severely_degraded":  dict(F_LU=1.00, F_MG=0.70, F_I=1.00, err=0.40),
    "improved_medium":    dict(F_LU=1.00, F_MG=1.14, F_I=1.00, err=0.11),
    "improved_high":      dict(F_LU=1.00, F_MG=1.14, F_I=1.11, err=0.11),
}


def factor(cls):
    f = F[cls]
    return f["F_LU"] * f["F_MG"] * f["F_I"]


def tier1_flux_benchmark():
    """Score the IPCC Tier 1 zero-net-exchange prediction on daily fluxes."""
    rows = []
    for target, conv, unit in [("CO2_flux", CO2_UMOL_TO_GC_DAY, "umol m-2 s-1"),
                               ("CH4_flux", CH4_NMOL_TO_GC_DAY, "nmol m-2 s-1")]:
        df, feats, meas, _ = load(target)
        trm, vam, tem = split_masks(df)

        # (a) guidelines-consistent Tier 1: zero net exchange
        # (b) charitable static baseline used previously: training-period mean
        const = df.loc[trm, target].mean()

        for split, m in [("val", vam), ("test", tem)]:
            y = df.loc[m, meas].dropna()
            for tag, pred in [("tier1_ipcc_zero", np.zeros(len(y))),
                              ("tier1_training_mean", np.full(len(y), const))]:
                r = metrics(y.values, pred)
                r.update(model=tag, split=split, target=target, unit=unit)
                rows.append(r)

        # annual sums implied by each estimator, on measured days
        te_y = df.loc[tem, meas].dropna()
        print(f"\n{target}: test mean={te_y.mean():.4f} {unit}, "
              f"sd={te_y.std():.4f}, n={len(te_y)}")
        print(f"  R2 of a zero predictor = -(mean/sd)^2 = "
              f"{-(te_y.mean()/te_y.std())**2:.4f}  (analytic check)")
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "exp2_tier1_ipcc_metrics.csv"), index=False)
    return out


def tier1_soc_benchmark():
    """Compare Tier 1 soil C stock change with the measured 2012-2016 change."""
    soc = pd.read_parquet(os.path.join(DATA, "soc_longterm.parquet"))
    g = soc[soc.year.isin([2012, 2016])]
    obs = g.groupby("year")["SOC_t_ha"].mean()
    obs_rate = (obs.loc[2016] - obs.loc[2012]) / 4.0

    # depth basis of the MEASURED stock:  stock = %C/100 * BD * depth_cm * 100
    m12 = g[g.year == 2012]
    depth_cm = (m12["SOC_t_ha"] /
                (m12["SOC_pct"] / 100 * m12["bulk_density"] * 100)).mean()

    rows = [dict(estimator="observed (measured surveys)",
                 rate_tC_ha_yr=obs_rate, basis=f"0-{depth_cm:.0f} cm measured",
                 note="2012 -> 2016 gridded surveys")]

    # Tier 1 proper: no management change -> zero, whatever the class
    for cls in F:
        rows.append(dict(estimator=f"IPCC Tier 1, class unchanged ({cls})",
                         rate_tC_ha_yr=0.0, basis="0-30 cm",
                         note="F ratio identical at both ends -> dC = 0"))

    # sensitivity: what if the class were (incorrectly) judged to have changed?
    base = obs.loc[2012]
    for a, b in [("nominal", "improved_medium"),
                 ("nominal", "improved_high"),
                 ("high_intensity", "improved_high"),
                 ("nominal", "high_intensity")]:
        rate = base * (factor(b) - factor(a)) / factor(a) / D_YEARS
        rows.append(dict(estimator=f"IPCC Tier 1, hypothetical {a} -> {b}",
                         rate_tC_ha_yr=rate, basis="applied to measured baseline",
                         note="upper bound if a management change HAD occurred"))

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "tier1_soc_comparison.csv"), index=False)
    print(f"\nMeasured stock depth basis: 0-{depth_cm:.1f} cm "
          f"(IPCC factors are defined for 0-30 cm)")
    print(out.round(3).to_string(index=False))
    return out, depth_cm


def figure(flux_metrics):
    df, feats, meas, _ = load("CO2_flux")
    _, _, tem = split_masks(df)
    d = df.loc[tem, [meas]].dropna()
    const = df.loc[split_masks(df)[0], "CO2_flux"].mean()

    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.plot(d.index, d[meas], ".", ms=3, color="k", label="observed (measured days)")
    ax.axhline(0.0, color="tab:red", lw=2,
               label="IPCC Tier 1 (Ch. 6): zero net exchange")
    ax.axhline(const, color="tab:orange", lw=2, ls="--",
               label=f"charitable static baseline (training mean = {const:.2f})")
    ax.set_ylabel("CO$_2$ flux (µmol m$^{-2}$ s$^{-1}$)")
    ax.set_xlabel("2023 test year")
    ax.legend(fontsize=7, ncol=3, loc="upper left")
    t = flux_metrics[(flux_metrics.target == "CO2_flux") &
                     (flux_metrics.split == "test")].set_index("model")
    ax.set_title(f"Tier 1 benchmarks on the 2023 test year — "
                 f"IPCC zero $R^2$={t.loc['tier1_ipcc_zero','R2']:.3f}, "
                 f"training-mean $R^2$={t.loc['tier1_training_mean','R2']:.3f}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "exp2_tier1_ipcc.png"))
    plt.close(fig)


if __name__ == "__main__":
    fm = tier1_flux_benchmark()
    print("\n" + fm[fm.split == "test"].round(3).to_string(index=False))
    tier1_soc_benchmark()
    figure(fm)
    print("\nwrote results + figure")
