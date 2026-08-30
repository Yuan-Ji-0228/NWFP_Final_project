"""
04_daily_features.py
====================
Aggregate the QC'd 15-min water/met/soil table and the 30-min EC table to a
DAILY resolution, then engineer features for modelling.

Aggregation rules:
  * Flux / rainfall  -> daily SUM   (with a completeness threshold: if >30% of
    the sub-daily slots are missing, the daily value is set to NaN).
  * State variables (temperature, moisture, concentrations, pH, FDOM, ...)
    -> daily MEAN.
  * A gap-fill mask is preserved so that, at evaluation time, metrics can be
    reported on measured points only.

Feature engineering (added to the daily water table for the FDOM experiment):
  * Lags of soil moisture and rainfall (t-1 ... t-7)
  * Rolling means (7/14/30 day) and antecedent precipitation index (API)
  * Cyclical day-of-year encoding (sin/cos)
  * Management features from field events (days_since_fertiliser, N_kg_ha_last)

Outputs:
  daily_water_features.parquet   - Green catchments, daily, ready for Exp 1
  daily_ec.parquet               - Tower 4 daily fluxes, ready for Exp 2
"""

import os
import re
import numpy as np
import pandas as pd

OUT_DIR = os.environ.get("NWFP_OUT", "../data")

COMPLETE_THRESH = 0.30   # if >30% of sub-daily slots missing -> daily NaN

# classify how each measurement aggregates
SUM_KEYS = ["Precipitation", "Flow"]        # accumulate over the day
# everything else -> mean


def agg_rule(col):
    for k in SUM_KEYS:
        if k in col:
            return "sum"
    return "mean"


def daily_aggregate(df, freq_per_day):
    """df: 15/30-min table with Datetime + value columns. Returns daily table."""
    df = df.set_index("Datetime")
    value_cols = [c for c in df.columns]
    day = df.resample("1D")

    out = {}
    for c in value_cols:
        rule = agg_rule(c)
        # completeness
        frac_present = day[c].count() / freq_per_day
        if rule == "sum":
            agg = day[c].sum(min_count=1)
        else:
            agg = day[c].mean()
        agg = agg.where(frac_present >= (1 - COMPLETE_THRESH), np.nan)
        out[c] = agg
    daily = pd.DataFrame(out)
    daily.index.name = "date"
    return daily


def add_time_features(df):
    doy = df.index.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["year"] = df.index.year
    df["month"] = df.index.month
    return df


def add_lags_rolls(df, base_cols, lags=(1, 2, 3, 7), rolls=(7, 14, 30)):
    for c in base_cols:
        if c not in df.columns:
            continue
        for L in lags:
            df[f"{c}__lag{L}"] = df[c].shift(L)
        for R in rolls:
            df[f"{c}__roll{R}"] = df[c].rolling(R, min_periods=max(1, R // 2)).mean()
    return df


def add_api(df, rain_col, k=0.9, window=30):
    """Antecedent Precipitation Index: API_t = sum_{i=1..window} k^i * rain_{t-i}"""
    if rain_col not in df.columns:
        return df
    rain = df[rain_col].fillna(0).values
    api = np.zeros(len(rain))
    weights = k ** np.arange(1, window + 1)
    for t in range(len(rain)):
        lo = max(0, t - window)
        seg = rain[lo:t][::-1]
        api[t] = np.sum(seg * weights[:len(seg)])
    df["API"] = api
    return df


def add_management(df, events_path):
    """days_since_fertiliser and last N rate, farm-level (Green)."""
    if not os.path.exists(events_path):
        return df
    ev = pd.read_parquet(events_path)
    if "Event_Date" not in ev.columns:
        return df
    fert = ev.dropna(subset=["Event_Date"])
    if "Field_Operation" in fert.columns:
        fert = fert[fert["Field_Operation"].astype(str).str.contains("Fertil", na=False)]
    fert = fert.sort_values("Event_Date")
    fdates = fert["Event_Date"].dt.normalize().values
    fN = fert["N_kg_ha"].values if "N_kg_ha" in fert.columns else np.full(len(fert), np.nan)

    days_since = []
    last_N = []
    for d in df.index:
        prior = fdates[fdates <= np.datetime64(d)]
        if len(prior):
            days_since.append((np.datetime64(d) - prior[-1]) / np.timedelta64(1, "D"))
            last_N.append(fN[len(prior) - 1])
        else:
            days_since.append(np.nan)
            last_N.append(np.nan)
    df["days_since_fertiliser"] = days_since
    df["last_N_kg_ha"] = last_N
    return df


def main():
    # ---- water / met / soil ----
    w = pd.read_parquet(os.path.join(OUT_DIR, "measurements_15min_qc.parquet"))
    dailyw = daily_aggregate(w, freq_per_day=96)   # 96 x 15-min slots per day
    dailyw = add_time_features(dailyw)

    # base cols to lag: soil moisture, rainfall, flow for the target catchments
    base = [c for c in dailyw.columns
            if any(k in c for k in ["Soil Moisture", "Precipitation (mm) [Site]",
                                    "Flow (l/s)", "Turbidity", "Air Temperature"])]
    dailyw = add_lags_rolls(dailyw, base)
    dailyw = add_api(dailyw, "Precipitation (mm) [Site]")
    dailyw = add_management(dailyw, os.path.join(OUT_DIR, "field_events.parquet"))
    dailyw.to_parquet(os.path.join(OUT_DIR, "daily_water_features.parquet"))
    print(f"daily_water_features: {dailyw.shape[0]} days x {dailyw.shape[1]} cols")

    # ---- EC ----
    ec = pd.read_parquet(os.path.join(OUT_DIR, "ec_30min_qc.parquet"))
    dailyec = daily_aggregate(ec, freq_per_day=48)  # 48 x 30-min slots per day
    dailyec = add_time_features(dailyec)
    dailyec = add_lags_rolls(dailyec, ["TA", "SWIN", "TS", "SWC", "VPD"])
    dailyec = add_management(dailyec, os.path.join(OUT_DIR, "field_events.parquet"))
    dailyec.to_parquet(os.path.join(OUT_DIR, "daily_ec.parquet"))
    print(f"daily_ec: {dailyec.shape[0]} days x {dailyec.shape[1]} cols")

    # quick coverage print
    for name, d, tgt in [("FDOM C4", dailyw,
                          "Fluorescent Dissolved Organic Matter (ug/l QSU) [Catchment 4 After  2013/08/13]"),
                         ("CO2_flux", dailyec, "CO2_flux"),
                         ("CH4_flux", dailyec, "CH4_flux")]:
        if tgt in d.columns:
            print(f"  daily {name}: {d[tgt].notna().sum()}/{len(d)} days "
                  f"({100*d[tgt].notna().mean():.0f}%)")


if __name__ == "__main__":
    main()
