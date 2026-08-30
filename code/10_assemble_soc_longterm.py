"""
10_assemble_soc_longterm.py
===========================
Assemble a single long-term SOC dataset for the Green farmlet from three sources
with DIFFERENT sampling designs:

  * 2012, 2016  -> high-spatial-resolution GRIDDED surveys (many GPS-located
                   points per field, one visit per year). Columns use the older
                   naming ('Total-C (% of DM)', with Easting/Northing, bulk
                   density, SOM).
  * 2018-2023   -> low-spatial-resolution but FREQUENT surveys (few bulked
                   samples per field, quarterly). Columns use newer naming
                   ('Total C (% w/w)').

The two designs are NOT interchangeable, so we keep a `sampling_design` flag
('gridded' vs 'routine') and a `has_coords` flag. This lets Experiment 3 either
model them separately or pool them with the design as a covariate, and report the
distinction honestly (as Segura et al. 2024 also note).

Harmonisation:
  * Total C     -> single column `SOC_pct` (from 'Total-C (% of DM)' or 'Total C (% w/w)')
  * Total N     -> `TN_pct` where available
  * bulk density-> `bulk_density` (2016 gridded only) -> enables t C/ha conversion
  * pH, SOM     -> carried where present
  * Field, year, Easting, Northing, sampling_design

Green farmlet fields (per Design & Development guide, catchments 4,5,6,12,13):
  Bottom Burrows, Burrows, Orchard Dean North, Orchard Dean South, Golden Rove,
  Dairy North, Longlands South.  (Top Burrows belongs to pre-2013 C4 and is
  EXCLUDED, since the study period is 2013+.)

Output: soc_longterm.parquet
"""

import os
import glob
import numpy as np
import pandas as pd

DATA = os.environ.get("NWFP_OUT", "../data")
HIST = os.environ.get("NWFP_SOC_HIST", "../../soc_hist")   # 2012/2016 CSVs
ANC = os.environ.get("NWFP_RAW_ANC", "../../all")          # 2018-2023 CSVs

# Green farmlet fields (normalised names). Field labels in the raw files
# sometimes repeat ("Burrows, Burrows") or vary, so we match by substring.
GREEN_FIELDS = ["Bottom Burrows", "Burrows", "Orchard Dean North",
                "Orchard Dean South", "Golden Rove", "Dairy North",
                "Longlands South"]
EXCLUDE = ["Top Burrows"]   # pre-2013 C4 sub-field, outside study period


def norm_field(raw):
    if pd.isna(raw):
        return None
    s = str(raw)
    for ex in EXCLUDE:
        if ex in s:
            return None
    # order matters: check the more specific names first
    for f in ["Bottom Burrows", "Orchard Dean North", "Orchard Dean South",
              "Longlands South", "Dairy North", "Golden Rove", "Burrows"]:
        if f in s:
            return f
    return None


def load_gridded(path, year):
    df = pd.read_csv(path, encoding="latin-1")
    out = pd.DataFrame()
    out["SOC_pct"] = pd.to_numeric(df.get("Total-C (% of DM)"), errors="coerce")
    out["TN_pct"] = pd.to_numeric(df.get("Total-N (% of DM)"), errors="coerce")
    out["SOM_pct"] = pd.to_numeric(df.get("SOM (% of DM)"), errors="coerce")
    out["bulk_density"] = pd.to_numeric(df.get("Bulk density (g/cm3)"), errors="coerce")
    out["pH"] = pd.to_numeric(df.get("pH"), errors="coerce")
    out["Easting"] = pd.to_numeric(df.get("Easting"), errors="coerce")
    out["Northing"] = pd.to_numeric(df.get("Northing"), errors="coerce")
    out["Field"] = df["Field"].apply(norm_field)
    out["year"] = year
    out["sampling_design"] = "gridded"
    out = out.dropna(subset=["SOC_pct", "Field"])
    return out


def load_routine(anc_dir):
    files = sorted(glob.glob(os.path.join(
        anc_dir, "Field Survey Data_Format 1_Soil Chemistry*.csv")))
    frames = []
    for f in files:
        df = pd.read_csv(f, encoding="latin-1")
        o = pd.DataFrame()
        o["SOC_pct"] = pd.to_numeric(df.get("Total C (% w/w)"), errors="coerce")
        o["TN_pct"] = pd.to_numeric(df.get("Total N (% w/w)"), errors="coerce")
        o["SOM_pct"] = pd.to_numeric(df.get("Organic matter LOI (%w/w)"), errors="coerce")
        o["bulk_density"] = np.nan     # not in routine surveys
        o["pH"] = pd.to_numeric(df.get("pH water [1:2.5]"), errors="coerce")
        o["Easting"] = pd.to_numeric(df.get("Easting"), errors="coerce")
        o["Northing"] = pd.to_numeric(df.get("Northing"), errors="coerce")
        o["Field"] = df["Field"].apply(norm_field)
        d = pd.to_datetime(df.get("Sample_date"), format="%d/%m/%Y", errors="coerce")
        o["year"] = d.dt.year
        o["sampling_design"] = "routine"
        frames.append(o)
    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["SOC_pct", "Field", "year"])
    out["year"] = out["year"].astype(int)
    # sentinel cleanup
    out.loc[out["SOC_pct"] <= -9999, "SOC_pct"] = np.nan
    out = out.dropna(subset=["SOC_pct"])
    return out


def main():
    parts = []
    for pat, yr in [("*Soil Chemistry*2011-12-31_2012*.csv", 2012),
                    ("*Soil Chemistry*2015-12-31_2016*.csv", 2016)]:
        hits = glob.glob(os.path.join(HIST, pat))
        if hits:
            parts.append(load_gridded(hits[0], yr))
            print(f"loaded gridded {yr}: {len(parts[-1])} Green points")
        else:
            print(f"[warn] gridded {yr} not found with pattern {pat}")

    routine = load_routine(ANC)
    parts.append(routine)
    print(f"loaded routine 2018-2023: {len(routine)} Green points")

    soc = pd.concat(parts, ignore_index=True)
    soc["has_coords"] = soc["Easting"].notna() & soc["Northing"].notna()

    # t C/ha for the 0-10 cm layer where bulk density exists:
    #   SOC (t/ha) = SOC% /100 * BD (g/cm3) * depth(cm) * 100
    #   (0-10 cm, factor 100 converts to t/ha)
    depth_cm = 10
    soc["SOC_t_ha"] = np.where(
        soc["bulk_density"].notna(),
        soc["SOC_pct"] / 100 * soc["bulk_density"] * depth_cm * 100,
        np.nan)

    soc.to_parquet(os.path.join(DATA, "soc_longterm.parquet"))

    print("\n=== long-term SOC dataset ===")
    print(f"total Green SOC observations: {len(soc)}")
    print(soc.groupby(["year", "sampling_design"]).size().to_string())
    print(f"\nwith bulk density (t C/ha available): {soc['SOC_t_ha'].notna().sum()}")
    print(f"with GPS coordinates: {soc['has_coords'].sum()}")
    print(f"\nSOC_pct by field (mean):")
    print(soc.groupby("Field")["SOC_pct"].agg(["count", "mean"]).round(2).to_string())


if __name__ == "__main__":
    main()
