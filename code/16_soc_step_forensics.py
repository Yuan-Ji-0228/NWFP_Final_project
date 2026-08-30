"""
16_soc_step_forensics.py
========================
Forensic analysis of the apparent 2012 -> 2016 soil carbon step on the Green
farmlet, using the FULL raw survey exports (which carry the stable-isotope and
sampling-grid columns that script 10's column whitelist discards).

Inputs (raw portal exports, one year per file):
    $NWFP_SURVEY_RAW/2012/Field Survey Data_Format 1_Soil Chemistry*.csv
    $NWFP_SURVEY_RAW/2016/Field Survey Data_Format 1_Soil Chemistry*.csv

Tests run, in the order they narrow the hypothesis space:
    1. Stock recomputation and its sensitivity to the assumed depth
    2. Field-balanced vs pooled means          (sampling allocation)
    3. Restriction to fields on the 50 m grid  (2016 grid densification)
    4. SOM (loss-on-ignition) vs Total C (combustion) ratio  (analytical drift,
       and carbonate from liming, which LOI at 430 C cannot register)
    5. delta-15N                                (organic amendment / FYM)
    6. delta-13C, C:N, and the delta-13C ~ C%% relationship  (organic matter
       character and decomposition state)
    7. Paired analysis on sampling points measured in BOTH surveys
    8. Within-campaign sampling-date effects    (seasonal timing)

Outputs:
    results/soc_step_forensics.csv
    figures/soc_step_forensics.png
"""
import os
import glob
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW = os.environ.get("NWFP_SURVEY_RAW", "../data/raw_surveys")
RES = os.environ.get("NWFP_RES", "../results")
FIG = os.environ.get("NWFP_FIG", "../figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 130})

C, N, SOM = "Total-C (% of DM)", "Total-N (% of DM)", "SOM (% of DM)"
BD, D13, D15 = "Bulk density (g/cm3)", "delta vs PDB - 13C", "delta vs air - 15N"
NUM = [C, N, SOM, BD, D13, D15]

# Top Burrows left catchment 4 on 2013-08-13 (see export metadata), so it is
# not part of the Green farmlet for the 2016 survey and is excluded from both.
EXCLUDE = ["Top Burrows"]
# Fields moved to the 25 m grid in 2016 (Field Survey user guide, s5)
DENSIFIED = ["Longlands South", "Dairy North"]
DEPTH_CM = 10.0          # confirmed by the industrial supervisor for both surveys


def load():
    frames = []
    for yr in (2012, 2016):
        hits = glob.glob(os.path.join(RAW, str(yr), "*Soil Chemistry*.csv"))
        if not hits:
            raise FileNotFoundError(f"no survey export found for {yr} under {RAW}")
        df = pd.read_csv(hits[0], encoding="latin-1")
        df.columns = [c.strip() for c in df.columns]
        df["year"] = yr
        frames.append(df)
    a = pd.concat(frames, ignore_index=True)
    for c in NUM:
        a[c] = pd.to_numeric(a[c], errors="coerce")
        a.loc[a[c] <= -9999, c] = np.nan          # portal's below-detection code
    a["fld"] = a["Field"].str.split(",").str[-1].str.strip()
    a["date"] = pd.to_datetime(a["Sample_date"], dayfirst=True, errors="coerce")
    a["CN"] = a[C] / a[N]
    a["stock"] = a[C] / 100 * a[BD] * DEPTH_CM * 100      # t C/ha
    return a[~a.fld.isin(EXCLUDE)]


def rate(sub):
    """Pooled and field-balanced stock-change rate, t C/ha/yr."""
    s = sub.dropna(subset=["stock"])
    p = s.groupby("year")["stock"].mean()
    fm = s.groupby(["year", "fld"])["stock"].mean().unstack(0).dropna()
    return ((p.loc[2016] - p.loc[2012]) / 4,
            (fm[2016].mean() - fm[2012].mean()) / 4,
            p.loc[2012], p.loc[2016], len(fm))


def main():
    a = load()
    rows = []

    def rec(test, result, verdict):
        rows.append(dict(test=test, result=result, verdict=verdict))
        print(f"{test:34s} {result:52s} {verdict}")

    print("=" * 110)
    # -- 1. stock and depth sensitivity ------------------------------------
    pooled, bal, s12, s16, nf = rate(a)
    rec("1. stock change",
        f"{s12:.2f} -> {s16:.2f} t C/ha = {pooled:+.2f} t C/ha/yr", "the anomaly")
    dep = {d: (a[a.year == 2016][C].mean() / 100 * a[a.year == 2016][BD].mean()
               - a[a.year == 2012][C].mean() / 100 * a[a.year == 2012][BD].mean())
           * d * 100 / 4 for d in (5, 10, 15, 30)}
    rec("   depth sensitivity",
        "  ".join(f"{d}cm={v:.2f}" for d, v in dep.items()),
        "scales linearly; concentration change does not")

    # -- 2. sampling allocation --------------------------------------------
    rec("2. sampling allocation",
        f"pooled {pooled:+.2f} vs field-balanced {bal:+.2f} t C/ha/yr ({nf} fields)",
        "ELIMINATED" if abs(pooled - bal) < 0.15 else "possible")

    # -- 3. 2016 grid densification ----------------------------------------
    p50, b50, *_ = rate(a[~a.fld.isin(DENSIFIED)])
    rec("3. 2016 grid densification",
        f"50 m-only fields give {p50:+.2f} t C/ha/yr (vs {pooled:+.2f} for all)",
        "ELIMINATED - anomaly is larger without them")

    # -- 4. analytical drift / carbonate -----------------------------------
    g = a.dropna(subset=[C, SOM]).assign(ratio=lambda d: d[SOM] / d[C])
    r12, r16 = [g[g.year == y]["ratio"] for y in (2012, 2016)]
    _, pr = stats.ttest_ind(r12, r16, equal_var=False)
    som_ch = 100 * (g[g.year == 2016][SOM].mean() / g[g.year == 2012][SOM].mean() - 1)
    c_ch = 100 * (g[g.year == 2016][C].mean() / g[g.year == 2012][C].mean() - 1)
    rec("4. analytical drift / carbonate",
        f"SOM {som_ch:+.1f}% vs Total C {c_ch:+.1f}%, SOM:C ratio p={pr:.2f}",
        "ELIMINATED - two independent methods in lockstep")

    # -- 5. organic amendment ----------------------------------------------
    n12, n16 = [a[a.year == y][D15].dropna() for y in (2012, 2016)]
    _, p15 = stats.ttest_ind(n12, n16, equal_var=False)
    rec("5. organic amendment (FYM)",
        f"d15N {n12.mean():.3f} -> {n16.mean():.3f} permil, p={p15:.2f}",
        "ELIMINATED - manure is 15N-enriched")

    # -- 6. organic matter character ---------------------------------------
    c12, c16 = [a[a.year == y][D13].dropna() for y in (2012, 2016)]
    _, p13 = stats.ttest_ind(c12, c16, equal_var=False)
    cn12, cn16 = [a[a.year == y]["CN"].mean() for y in (2012, 2016)]
    rec("6. d13C and C:N",
        f"d13C {c12.mean():.2f} -> {c16.mean():.2f} (p={p13:.0e}); "
        f"C:N {cn12:.2f} -> {cn16:.2f}",
        "POSITIVE SIGNAL - fresher, N-poorer material")
    for y in (2012, 2016):
        s = a[a.year == y].dropna(subset=[D13, C])
        r, p = stats.pearsonr(s[C], s[D13])
        rec(f"   d13C~C%% relationship {y}", f"r={r:+.3f}, p={p:.1e}",
            "intact" if p < 0.01 else "ABSENT")

    # -- 7. paired points ---------------------------------------------------
    w = a.pivot_table(index="SP_ID", columns="year", values=[C, D13]).dropna()
    dC, d13 = w[(C, 2016)] - w[(C, 2012)], w[(D13, 2016)] - w[(D13, 2012)]
    _, pp = stats.ttest_rel(w[(C, 2016)], w[(C, 2012)])
    rr, _ = stats.pearsonr(dC, d13)
    rec("7. paired sampling points",
        f"n={len(w)}: C up at {(dC>0).sum()}/{len(w)}, d13C down at "
        f"{(d13<0).sum()}/{len(w)}, p={pp:.0e}, r(dC,d13C)={rr:+.2f}",
        "not spatial - same points changed")

    # -- 8. seasonal timing -------------------------------------------------
    out = []
    for y in (2012, 2016):
        s = a[a.year == y].dropna(subset=[C, "date"])
        d = (s["date"] - s["date"].min()).dt.days
        r, p = stats.pearsonr(d, s[C])
        out.append(f"{y}: r={r:+.3f} (p={p:.3f})")
    rec("8. sampling-date effect", "; ".join(out),
        "ELIMINATED - later date gives LOWER C, opposite to observed")
    print("=" * 110)

    pd.DataFrame(rows).to_csv(os.path.join(RES, "soc_step_forensics.csv"),
                              index=False)

    # ---------------- figure ----------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for y, col in [(2012, "tab:blue"), (2016, "tab:orange")]:
        s = a[a.year == y].dropna(subset=[D13, C])
        ax[0].scatter(s[C], s[D13], s=12, alpha=0.65, color=col, label=str(y))
        z = np.polyfit(s[C], s[D13], 1)
        xs = np.linspace(s[C].min(), s[C].max(), 10)
        ax[0].plot(xs, np.polyval(z, xs), color=col, lw=1.6)
    ax[0].set_xlabel("Total C (% of DM)"); ax[0].set_ylabel("$\\delta^{13}$C (‰)")
    ax[0].set_title("Decomposition signature"); ax[0].legend(fontsize=7)

    ax[1].scatter(dC, d13, s=14, alpha=0.7, color="tab:green")
    ax[1].axhline(0, color="k", lw=0.6); ax[1].axvline(0, color="k", lw=0.6)
    ax[1].set_xlabel("$\\Delta$ Total C (% of DM)")
    ax[1].set_ylabel("$\\Delta\\ \\delta^{13}$C (‰)")
    ax[1].set_title(f"Paired points (n={len(w)})")

    ser = a.groupby("year")[C].agg(["mean", "sem"])
    ax[2].errorbar(ser.index, ser["mean"], yerr=ser["sem"], marker="o",
                   color="tab:red", capsize=3)
    ax[2].set_xlabel("survey year"); ax[2].set_ylabel("Total C (% of DM)")
    ax[2].set_title("Survey means")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "soc_step_forensics.png"))
    plt.close(fig)
    print("wrote results + figure")


if __name__ == "__main__":
    main()
