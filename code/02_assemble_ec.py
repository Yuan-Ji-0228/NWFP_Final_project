"""
02_assemble_ec.py
=================
Assemble the six annual `greenhouse_*.csv` eddy-covariance files (Tower 4,
Green farmlet) into a continuous 30-minute flux series, 2018-2023, and apply
standard EC quality control.

QC steps (following Zhu et al. 2023, Agric. For. Meteorol.):
  1. Concatenate annual files, parse Datetime, reindex to regular 30-min grid.
  2. SSITC test filter: drop fluxes whose *_SSITC_TEST flag == 2 (poor quality).
     (0 = high quality, 1 = moderate, 2 = poor -> discard.)
  3. u* (friction velocity) filter: drop night-time fluxes when USTAR is below a
     threshold (default 0.1 m/s) because turbulence is too weak for EC to be valid.
  4. Keep the raw fluxes too, so the effect of each filter can be reported.

Outputs:
  ec_30min_qc.parquet          - filtered fluxes + key drivers
  qc_summary_ec.csv            - how much each filter removed

Note: FN2O is present as a column but empty for all years (confirmed in EDA);
it is carried through but will be all-NaN.
"""

import glob
import os
import pandas as pd
import numpy as np

RAW_DIR = os.environ.get("NWFP_RAW_EC", "../../ghg")
OUT_DIR = os.environ.get("NWFP_OUT", "../data")
os.makedirs(OUT_DIR, exist_ok=True)

USTAR_THRESHOLD = 0.1   # m/s ; conservative default, revisit per-site in Ch. 3
SSITC_DISCARD = 2       # flag value meaning "poor" -> discard

# flux columns we care about  (name -> friendly)
FLUX = {
    "FC_1_1_1": "CO2_flux",       # umol CO2 m-2 s-1  (NEE proxy)
    "FCH4_1_1_1": "CH4_flux",     # nmol CH4 m-2 s-1
    "FN2O": "N2O_flux",           # nmol N2O m-2 s-1 (empty)
    "LE_1_1_1": "LE",             # latent heat
    "H_1_1_1": "H",               # sensible heat
}
SSITC = {
    "FC_1_1_1": "FC_SSITC_TEST_1_1_1",
    "FCH4_1_1_1": "FCH4_SSITC_TEST_1_1_1",
    "LE_1_1_1": "LE_SSITC_TEST_1_1_1",
    "H_1_1_1": "H_SSITC_TEST_1_1_1",
}
# drivers to keep for gap-filling / modelling
DRIVERS = ["USTAR_0_0_1", "TA_0_0_1", "RH_0_0_1", "VPD_0_0_1", "PA_0_0_1",
           "WS_0_0_1", "WD_0_0_1", "SWIN_1_1_1", "PPFD_1_1_1", "RN_1_1_1",
           "TS_1_1_1", "SWC_1_1_1", "MO_LENGTH_0_0_1", "ZL_0_0_1",
           "FETCH_70_0_0_1", "FETCH_80_0_0_1", "FETCH_90_0_0_1"]


def load_and_concat(raw_dir):
    files = sorted(glob.glob(os.path.join(raw_dir, "greenhouse_*.csv")))
    print(f"Found {len(files)} EC files")
    frames = []
    for f in files:
        df = pd.read_csv(f, encoding="latin-1", low_memory=False)
        df["Datetime"] = pd.to_datetime(df["Datetime"], format="%Y/%m/%d %H:%M:%S",
                                        errors="coerce")
        frames.append(df)
        print(f"  {os.path.basename(f)}: {len(df)} rows")
    alld = pd.concat(frames, ignore_index=True, sort=False)
    alld = alld.dropna(subset=["Datetime"]).drop_duplicates("Datetime", keep="first")
    alld = alld.sort_values("Datetime").reset_index(drop=True)
    return alld


def clean_numeric(s):
    return pd.to_numeric(s, errors="coerce")


def main():
    df = load_and_concat(RAW_DIR)

    # detect actual column names (they may carry unit suffixes)
    def find(base):
        for c in df.columns:
            if c == base or c.startswith(base + " "):
                return c
        return None

    out = df[["Datetime"]].copy()
    summary = []

    for base, friendly in FLUX.items():
        col = find(base)
        if col is None:
            print(f"  [warn] flux {base} not found")
            out[friendly] = np.nan
            continue
        vals = clean_numeric(df[col])
        n_raw = vals.notna().sum()

        # SSITC filter
        n_after_ssitc = n_raw
        if base in SSITC:
            scol = find(SSITC[base])
            if scol is not None:
                flag = clean_numeric(df[scol])
                vals = vals.where(flag != SSITC_DISCARD, np.nan)
                n_after_ssitc = vals.notna().sum()

        out[friendly] = vals
        summary.append({"flux": friendly, "n_raw": int(n_raw),
                        "n_after_ssitc": int(n_after_ssitc)})

    # carry drivers
    for d in DRIVERS:
        col = find(d)
        out[d.split("_0")[0].split("_1")[0]] = clean_numeric(df[col]) if col else np.nan

    # u* filter on carbon/methane fluxes at night (SWIN < 20 W/m2 ~ night)
    ustar_col = find("USTAR_0_0_1")
    swin_col = find("SWIN_1_1_1")
    if ustar_col and swin_col:
        ustar = clean_numeric(df[ustar_col])
        swin = clean_numeric(df[swin_col])
        night = swin < 20
        low_turb = ustar < USTAR_THRESHOLD
        drop = night & low_turb
        for friendly in ["CO2_flux", "CH4_flux"]:
            before = out[friendly].notna().sum()
            out.loc[drop, friendly] = np.nan
            after = out[friendly].notna().sum()
            for row in summary:
                if row["flux"] == friendly:
                    row["n_after_ustar"] = int(after)
                    row["pct_removed_total"] = round(100*(1-after/row["n_raw"]), 1) if row["n_raw"] else np.nan
        print(f"u* filter: flagged {int(drop.sum())} night-time low-turbulence half-hours")

    # regular 30-min grid
    full = pd.date_range(out["Datetime"].min(), out["Datetime"].max(), freq="30min")
    out = out.set_index("Datetime").reindex(full).rename_axis("Datetime").reset_index()

    out.to_parquet(os.path.join(OUT_DIR, "ec_30min_qc.parquet"))
    pd.DataFrame(summary).to_csv(os.path.join(OUT_DIR, "qc_summary_ec.csv"), index=False)
    print(f"\nSaved -> ec_30min_qc.parquet  ({len(out)} rows)")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
