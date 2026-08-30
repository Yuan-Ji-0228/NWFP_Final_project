"""
03_assemble_ancillary.py
========================
Assemble the low-frequency / event data used as targets and features:

  * Soil Chemistry & Physics  -> SOC target (Total C % w/w) + covariates.
  * Field Events              -> management features (fertiliser N applied, etc.)
  * Animal location counts    -> stocking density per catchment.

Each type has six annual CSVs. We concatenate, parse dates, and save tidy tables.
"""

import glob
import os
import re
import pandas as pd
import numpy as np

RAW_DIR = os.environ.get("NWFP_RAW_ANC", "../../all")
OUT_DIR = os.environ.get("NWFP_OUT", "../data")
os.makedirs(OUT_DIR, exist_ok=True)


def concat_annual(pattern, date_col, date_fmt="%d/%m/%Y"):
    files = sorted(glob.glob(os.path.join(RAW_DIR, pattern)))
    frames = []
    for f in files:
        df = pd.read_csv(f, encoding="latin-1", low_memory=False)
        frames.append(df)
    alld = pd.concat(frames, ignore_index=True, sort=False)
    if date_col in alld.columns:
        alld[date_col] = pd.to_datetime(alld[date_col], format=date_fmt, errors="coerce")
    # drop duplicate rows that recur across year-boundary files
    alld = alld.drop_duplicates()
    return alld


def soil_chemistry():
    df = concat_annual("Field Survey Data_Format 1_Soil Chemistry*.csv", "Sample_date")
    # SOC proxies
    keep = ["Sample_date", "Field", "Flume", "Easting", "Northing",
            "Total C (% w/w)", "Total N (% w/w)", "Organic matter LOI (%w/w)",
            "pH water [1:2.5]", "Dry Matter (%)", "comments"]
    keep = [c for c in keep if c in df.columns]
    out = df[keep].copy()
    for c in ["Total C (% w/w)", "Total N (% w/w)", "Organic matter LOI (%w/w)",
              "pH water [1:2.5]", "Dry Matter (%)"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
            # sentinel -99999 -> NaN
            out.loc[out[c] <= -9999, c] = np.nan
    out["year"] = out["Sample_date"].dt.year
    # season from comments if present
    if "comments" in out.columns:
        out["season"] = out["comments"].str.extract(r"(Spring|Summer|Autumn|Winter)", expand=False)
    out = out.dropna(subset=["Total C (% w/w)"])  # keep only rows with a carbon measurement
    out.to_parquet(os.path.join(OUT_DIR, "soc_samples.parquet"))
    print(f"SOC: {len(out)} carbon observations, "
          f"{out['Field'].nunique()} fields, years {sorted(out['year'].dropna().unique().astype(int))}")
    return out


def field_events():
    df = concat_annual("Field Event Data_Format 1_*.csv", "Event_Date")
    for c in ["Total_application_in_Units", "Application_rate_per_ha", "Total_tractor_hours"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    # extract N% from Application_Info like "(20% N; 4.5% P2O5; ...)"
    def n_pct(s):
        if pd.isna(s):
            return np.nan
        m = re.search(r"([\d.]+)%\s*N\b", str(s))
        return float(m.group(1)) if m else np.nan
    if "Application_Info" in df.columns:
        df["N_pct"] = df["Application_Info"].apply(n_pct)
        # kg N per ha = rate_per_ha (kg product/ha) * N% / 100 for fertiliser rows
        df["N_kg_ha"] = df["Application_rate_per_ha"] * df["N_pct"] / 100.0
    df.to_parquet(os.path.join(OUT_DIR, "field_events.parquet"))
    fert = df[df.get("Field_Operation", "").astype(str).str.contains("Fertil", na=False)] \
        if "Field_Operation" in df.columns else df
    print(f"Field events: {len(df)} rows; {len(fert)} fertiliser applications")
    return df


def livestock():
    df = concat_annual("Animal_location_counts_Cattle*.csv", None)
    # find a date column
    date_c = next((c for c in df.columns if "date" in c.lower()), None)
    print(f"Livestock (cattle): {len(df)} rows; columns = {list(df.columns)[:8]}")
    df.to_parquet(os.path.join(OUT_DIR, "livestock_cattle.parquet"))
    return df


def main():
    print("=== Soil chemistry (SOC) ===");  soil_chemistry()
    print("\n=== Field events ===");         field_events()
    print("\n=== Livestock ===");            livestock()
    print("\nAll ancillary tables saved to", OUT_DIR)


if __name__ == "__main__":
    main()
