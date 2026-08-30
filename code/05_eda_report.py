"""
05_eda_report.py
================
Produce the data-availability figures for the dissertation Chapter 3 / the
supervisor meeting:

  fig1_missingness_water.png   - monthly missing-% heatmap, key water variables
  fig2_missingness_ec.png      - monthly missing-% heatmap, EC fluxes + drivers
  fig3_target_coverage.png     - daily coverage of the three modelling targets
  fig4_soc_samplesize.png      - SOC sample size by field x year
  fig5_split_timeline.png      - train/val/test split with target coverage

All figures use only measured (post-QC) values.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

OUT_DIR = os.environ.get("NWFP_OUT", "../data")
FIG_DIR = os.environ.get("NWFP_FIG", "../figures")
os.makedirs(FIG_DIR, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 130})

GREEN_CMAP = LinearSegmentedColormap.from_list("miss", ["#1a5e3a", "#e8f0e3", "#c0392b"])


def monthly_missing(df, cols, dt_col="Datetime"):
    d = df[[dt_col] + [c for c in cols if c in df.columns]].copy()
    d["ym"] = pd.to_datetime(d[dt_col]).dt.to_period("M")
    grp = d.groupby("ym")
    miss = 1 - grp[[c for c in cols if c in df.columns]].apply(lambda x: x.notna().mean())
    return (miss * 100)


def heatmap(miss_df, title, path, short_labels=None):
    fig, ax = plt.subplots(figsize=(min(16, 0.28*len(miss_df)+3), 0.42*miss_df.shape[1]+2))
    data = miss_df.T.values
    im = ax.imshow(data, aspect="auto", cmap=GREEN_CMAP, vmin=0, vmax=100)
    ax.set_yticks(range(miss_df.shape[1]))
    labels = short_labels if short_labels else miss_df.columns
    ax.set_yticklabels(labels, fontsize=7)
    xt = range(0, len(miss_df), max(1, len(miss_df)//24))
    ax.set_xticks(list(xt))
    ax.set_xticklabels([str(miss_df.index[i]) for i in xt], rotation=90, fontsize=6)
    cb = fig.colorbar(im, ax=ax, shrink=0.6)
    cb.set_label("% missing (post-QC)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def short(col):
    c = col.replace(" [Catchment", " [C").replace(" After  2013/08/13", "").replace("]", "]")
    c = c.replace("(ug/l QSU)", "").replace("(mg/l)", "").replace("(oC)", "") \
         .replace("(l/s)", "").replace("(%)", "").replace("(FNU)", "").replace("(uS/cm)", "")
    return c.strip()[:38]


def fig_water(w):
    key = ["Fluorescent Dissolved Organic Matter (ug/l QSU) [Catchment 4 After  2013/08/13]",
           "Turbidity (FNU) [Catchment 4 After  2013/08/13]",
           "Flow (l/s) [Catchment 4 After  2013/08/13]",
           "Nitrite and Nitrate (mg/l) [Catchment 4 After  2013/08/13]",
           "Soil Moisture @ 10cm Depth (%) [Catchment 4 After  2013/08/13]",
           "Soil Temperature @ 15cm Depth (oC) [Catchment 4 After  2013/08/13]",
           "Precipitation (mm) [Site]", "Air Temperature (oC) [Site]",
           "Solar Radiation (W/m2) [Site]", "Relative Humidity (% RH) [Site]"]
    miss = monthly_missing(w, key)
    heatmap(miss, "Monthly missingness (post-QC): water / met / soil, Catchment 4 (Green)",
            os.path.join(FIG_DIR, "fig1_missingness_water.png"),
            short_labels=[short(c) for c in miss.columns])


def fig_ec(ec):
    key = ["CO2_flux", "CH4_flux", "N2O_flux", "TA", "SWIN", "TS", "SWC", "VPD", "USTAR"]
    key = [c for c in key if c in ec.columns]
    miss = monthly_missing(ec, key)
    heatmap(miss, "Monthly missingness (post-QC): eddy-covariance fluxes + drivers, Tower 4",
            os.path.join(FIG_DIR, "fig2_missingness_ec.png"), short_labels=key)


def fig_target_coverage(dw, dec):
    fig, axes = plt.subplots(3, 1, figsize=(12, 6), sharex=True)
    fdom = "Fluorescent Dissolved Organic Matter (ug/l QSU) [Catchment 4 After  2013/08/13]"
    series = [(dw, fdom, "FDOM (Catchment 4)", "#1a5e3a"),
              (dec, "CO2_flux", "CO2 flux / NEE (Tower 4)", "#2874a6"),
              (dec, "CH4_flux", "CH4 flux (Tower 4)", "#b9770e")]
    for ax, (d, col, name, color) in zip(axes, series):
        if col in d.columns:
            present = d[col].notna().astype(int)
            ax.fill_between(d.index, 0, present, step="mid", color=color, alpha=0.8)
            ax.set_yticks([]); ax.set_ylabel(name, fontsize=8, rotation=0, ha="right", va="center")
            ax.set_ylim(0, 1.1)
            cov = 100*present.mean()
            ax.text(0.995, 0.7, f"{cov:.0f}% of days", transform=ax.transAxes,
                    ha="right", fontsize=8, color=color, weight="bold")
    # split lines
    for ax in axes:
        for yr in ["2019","2020","2021","2022","2023"]:
            ax.axvline(pd.Timestamp(f"{yr}-01-01"), color="grey", lw=0.5, ls=":")
        ax.axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2023-01-01"),
                   color="orange", alpha=0.08)
        ax.axvspan(pd.Timestamp("2023-01-01"), pd.Timestamp("2024-01-01"),
                   color="red", alpha=0.08)
    axes[0].set_title("Daily coverage of modelling targets  "
                      "(orange = 2022 validation, red = 2023 test)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_target_coverage.png"), bbox_inches="tight")
    plt.close(fig)
    print("saved fig3_target_coverage.png")


def fig_soc(soc):
    piv = soc.pivot_table(index="Field", columns="year",
                          values="Total C (% w/w)", aggfunc="count").fillna(0)
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(piv.values, cmap="Greens", aspect="auto")
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([int(c) for c in piv.columns])
    ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index, fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, int(piv.values[i, j]), ha="center", va="center", fontsize=8)
    ax.set_title(f"SOC (Total C) sample count by field x year  "
                 f"(total n = {int(piv.values.sum())})", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.7, label="# carbon samples")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_soc_samplesize.png"), bbox_inches="tight")
    plt.close(fig)
    print("saved fig4_soc_samplesize.png")


def main():
    w = pd.read_parquet(os.path.join(OUT_DIR, "measurements_15min_qc.parquet"))
    ec = pd.read_parquet(os.path.join(OUT_DIR, "ec_30min_qc.parquet"))
    dw = pd.read_parquet(os.path.join(OUT_DIR, "daily_water_features.parquet"))
    dec = pd.read_parquet(os.path.join(OUT_DIR, "daily_ec.parquet"))
    soc = pd.read_parquet(os.path.join(OUT_DIR, "soc_samples.parquet"))

    fig_water(w)
    fig_ec(ec)
    fig_target_coverage(dw, dec)
    fig_soc(soc)


if __name__ == "__main__":
    main()
