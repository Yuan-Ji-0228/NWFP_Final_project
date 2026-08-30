"""
06b_daily_ec_gapfilled.py
=========================
Rebuild the daily EC table from the GAP-FILLED 30-min fluxes so that CH4 (which
was only 11% at daily resolution when aggregated from raw data) becomes usable.

Daily NEE is the mean of the (gap-filled) half-hourly flux. A per-day measured
fraction is retained so Chapter 4 can weight or flag low-quality days.

Outputs: daily_ec_gapfilled.parquet
"""
import os
import numpy as np
import pandas as pd

DATA = os.environ.get("NWFP_OUT", "../data")


def main():
    ec = pd.read_parquet(os.path.join(DATA, "ec_30min_gapfilled.parquet")).set_index("Datetime")
    day = ec.resample("1D")

    out = pd.DataFrame(index=day.mean().index)
    # gap-filled daily means (full coverage)
    out["CO2_flux"] = day["CO2_flux_filled"].mean()
    out["CH4_flux"] = day["CH4_flux_filled"].mean()
    # measured-only daily means (for honest evaluation)
    out["CO2_flux_meas"] = ec["CO2_flux"].where(ec["CO2_flux_fillflag"] == 0).resample("1D").mean()
    out["CH4_flux_meas"] = ec["CH4_flux"].where(ec["CH4_flux_fillflag"] == 0).resample("1D").mean()
    # measured fraction per day
    out["CO2_measfrac"] = (ec["CO2_flux_fillflag"] == 0).resample("1D").mean()
    out["CH4_measfrac"] = (ec["CH4_flux_fillflag"] == 0).resample("1D").mean()

    # drivers (daily mean)
    for c in ["TA", "RH", "VPD", "PA", "WS", "SWIN", "PPFD", "RN", "USTAR"]:
        if c in ec.columns:
            out[c] = day[c].mean()

    out.index.name = "date"
    # time features
    doy = out.index.dayofyear
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["year"] = out.index.year
    out["month"] = out.index.month

    out.to_parquet(os.path.join(DATA, "daily_ec_gapfilled.parquet"))
    print(f"daily_ec_gapfilled: {len(out)} days")
    for c in ["CO2_flux", "CH4_flux"]:
        print(f"  {c}: gap-filled {100*out[c].notna().mean():.0f}%, "
              f"measured-only {100*out[c+'_meas'].notna().mean():.0f}%")


if __name__ == "__main__":
    main()
