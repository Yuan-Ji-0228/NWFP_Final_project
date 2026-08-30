"""
01_assemble_measurements.py
============================
Assemble the six annual `measurements_*.csv` files (water quality + meteorology +
soil) into a single continuous 15-minute time series for the NWFP Green farmlet,
2018-2023.

Steps:
  1. Concatenate the six annual CSVs (they overlap only at year boundaries).
  2. Parse the Datetime column.
  3. Split each variable into value / quality-flag pairs.
  4. Apply QC: keep only rows flagged 'Acceptable'; everything else -> NaN.
  5. Save the QC-filtered 15-min table as parquet.

Author: Yuan Ji  (MSc dissertation, UCL / Rothamsted)
"""

import glob
import os
import re
import pandas as pd
import numpy as np

RAW_DIR = os.environ.get("NWFP_RAW", "../../meas")   # dir with measurements_*.csv
OUT_DIR = os.environ.get("NWFP_OUT", "../data")
os.makedirs(OUT_DIR, exist_ok=True)

# QC flags we treat as usable. Everything else is set to NaN.
ACCEPTABLE_FLAGS = {"Acceptable"}


def load_and_concat(raw_dir):
    files = sorted(glob.glob(os.path.join(raw_dir, "measurements_*.csv")))
    if not files:
        raise FileNotFoundError(f"No measurements_*.csv in {raw_dir}")
    print(f"Found {len(files)} annual files")
    frames = []
    for f in files:
        # latin-1 because some unit strings contain non-UTF8 bytes (e.g. micro sign)
        df = pd.read_csv(f, encoding="latin-1", low_memory=False)
        df["Datetime"] = pd.to_datetime(df["Datetime"], format="%Y/%m/%d %H:%M:%S",
                                        errors="coerce")
        frames.append(df)
        print(f"  {os.path.basename(f)}: {len(df)} rows, {df.shape[1]} cols")
    # outer-align columns (2022/2023 lack phosphorus columns)
    alld = pd.concat(frames, ignore_index=True, sort=False)
    # drop exact-duplicate timestamps kept from adjoining files (keep first)
    alld = alld.drop_duplicates(subset="Datetime", keep="first")
    alld = alld.sort_values("Datetime").reset_index(drop=True)
    return alld


def apply_qc(df):
    """For every '<var>' with a matching '<var> Quality' column, blank out
    values whose flag is not Acceptable. Returns (values_df, flag_summary)."""
    value_cols = [c for c in df.columns
                  if not c.endswith("Quality")
                  and not c.endswith("Quality Last Modified")
                  and c != "Datetime"]

    out = df[["Datetime"]].copy()
    summary = []
    for vc in value_cols:
        qc_col = f"{vc} Quality"
        vals = pd.to_numeric(df[vc], errors="coerce")
        if qc_col in df.columns:
            flags = df[qc_col].astype(str)
            n_total = vals.notna().sum()
            mask_ok = flags.isin(ACCEPTABLE_FLAGS)
            vals_qc = vals.where(mask_ok, np.nan)
            n_kept = vals_qc.notna().sum()
            summary.append({
                "variable": vc,
                "n_raw_values": int(n_total),
                "n_after_qc": int(n_kept),
                "pct_removed": round(100 * (1 - n_kept / n_total), 2) if n_total else np.nan,
            })
            out[vc] = vals_qc
        else:
            out[vc] = vals
            summary.append({"variable": vc, "n_raw_values": int(vals.notna().sum()),
                            "n_after_qc": int(vals.notna().sum()), "pct_removed": 0.0})
    return out, pd.DataFrame(summary)


def main():
    alld = load_and_concat(RAW_DIR)
    print(f"\nConcatenated: {len(alld)} rows "
          f"({alld['Datetime'].min()} -> {alld['Datetime'].max()})")

    qc_vals, qc_summary = apply_qc(alld)

    # reindex onto a strict, regular 15-min grid so gaps become explicit NaN rows
    full_idx = pd.date_range(qc_vals["Datetime"].min(),
                             qc_vals["Datetime"].max(), freq="15min")
    qc_vals = (qc_vals.set_index("Datetime")
                      .reindex(full_idx)
                      .rename_axis("Datetime")
                      .reset_index())
    print(f"Reindexed onto regular 15-min grid: {len(qc_vals)} rows")

    qc_vals.to_parquet(os.path.join(OUT_DIR, "measurements_15min_qc.parquet"))
    qc_summary.to_csv(os.path.join(OUT_DIR, "qc_summary_measurements.csv"), index=False)
    print(f"\nSaved -> measurements_15min_qc.parquet")
    print(f"Saved -> qc_summary_measurements.csv")
    print("\nTop variables by % removed:")
    print(qc_summary.sort_values("pct_removed", ascending=False).head(10).to_string(index=False))


if __name__ == "__main__":
    main()
