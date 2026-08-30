# Developer Manual

How the code is organised, what it depends on, and how to get it running on a
machine that has never seen it before.

---

## 1. Where to find each piece of functionality

| I want to… | Look in | Key function / section |
|---|---|---|
| Change QC rules for water/met/soil channels | `01_assemble_measurements.py` | quality-flag filter; only `Acceptable` retained |
| Change eddy-covariance QC (SSITC, u\* threshold) | `02_assemble_ec.py` | `SSITC == 2` dropped; night-time `u* < 0.1 m/s` dropped |
| Change gap-filling behaviour | `06a_ec_gapfill.py` | `mds_fill()` for gaps < 7 days; RF for gaps ≥ 7 days |
| Add or remove flux predictors | `_exp2_common.py` | `build_design()` — the single source of truth for Experiment 2 features |
| Change the train/val/test split | `_exp2_common.py` | chronological: train 2018–21, val 2022, test 2023 |
| Add a model to Experiment 2 | `07_experiment2_full.py` | the model-ladder loop |
| Tune the LSTM | `08_experiment2_tune.py` | `KNOBS` block at the top of the file |
| Change the IPCC Tier 1 implementation | `14_tier1_ipcc.py` | 2019 Refinement Vol. 4 Ch. 6 stock-change factors |
| Change conformal interval methods | `13_conformal_uncertainty.py` | split conformal and CQR |
| Change SOC predictors | `11_experiment3_soc.py` | predictor list; **SOM and TN are deliberately excluded** |
| Change the FDOM coverage threshold | `09_experiment1_fdom.py` | catchments below 15% coverage are skipped |
| Change the FDOM→DOC coefficient | `12_objectiveD_carbon_budget.py` | placeholder constant — flagged in code |

`_exp2_common.py` is shared by `07`, `13` and `15`, so a change to the feature
set or the split propagates to all three. This is intentional: it is what makes
the learning-curve and training-target analyses comparable with the headline
Experiment 2 table.

---

## 2. Dependencies

| Library | Used for | Notes |
|---|---|---|
| `pandas` | all data handling | |
| `pyarrow` | Parquet I/O | required — the frozen datasets are Parquet |
| `numpy` | numerics | |
| `scikit-learn` | random forest, linear models, quantile GBM, metrics | |
| `xgboost` | gradient boosting | **results shift across versions — pin it** |
| `shap` | driver attribution (Exp 2 and 3) | |
| `matplotlib` | all figures | |
| `scipy` | statistical tests in `16` | usually pulled in by scikit-learn |
| `torch` | LSTM (Exp 1, Exp 2, learning curves) | optional; without it LSTM rows are silently skipped |

```bash
pip install pandas pyarrow numpy matplotlib scikit-learn xgboost shap scipy torch
```

CPU-only is sufficient. No GPU code paths are used.

---

## 3. Configuration

All paths are supplied through environment variables. Defaults are relative to
`code/`, so running from inside `code/` works with no configuration at all.

| Variable | Default | Meaning |
|---|---|---|
| `NWFP_OUT` | `../data` | frozen Parquet datasets (read and written) |
| `NWFP_RES` | `../results` | metric CSVs |
| `NWFP_FIG` | `../figures` | PNG figures |
| `NWFP_SURVEY_RAW` | `../data/raw_surveys` | 2012/2016 soil survey CSVs (script `16` only) |
| `NWFP_RAW`, `NWFP_RAW_EC`, `NWFP_RAW_ANC`, `NWFP_SOC_HIST` | — | raw portal CSV folders; needed only by `01–03` and `10` |

---

## 4. Running on a new server

```bash
git clone <repo-url> && cd <repo>
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # or the pip line in §2

cd code
export NWFP_OUT=../data NWFP_RES=../results NWFP_FIG=../figures
export NWFP_SURVEY_RAW=../data/raw_surveys

python 13_conformal_uncertainty.py       # smoke test — must print R2 0.3810…
```

Requirements: Python 3.10+, ~2 GB RAM, ~500 MB disk. Full pipeline ≈ 20 minutes
on a laptop CPU; ≈ 12 minutes without `torch`. No network access is needed once
the repository is cloned — all inputs are in `data/`.

**Run order matters.** `06a → 06b` regenerate two Parquet files that `07`, `12`,
`13` and `15` consume. Running `07` before `06b` will silently use a stale file.

---

## 5. Data flow

```
raw portal CSVs ──[01,02,03]──► measurements_15min_qc.parquet
                                ec_30min_qc.parquet
                                field_events.parquet, soc_samples.parquet
                                        │
2012/2016 surveys ──[10]──► soc_longterm.parquet
                                        │
                        [04] ──► daily_water_features.parquet, daily_ec.parquet
                        [06a] ─► ec_30min_gapfilled.parquet
                        [06b] ─► daily_ec_gapfilled.parquet
                                        │
        ┌───────────────┬───────────────┼───────────────┬──────────────┐
      [09]            [07]            [11]            [12]         [13,14,15,16]
     Obj A           Obj B           Obj C           Obj D          analyses
```

---

## 6. Gotchas

- **`06_experiment2_ghg.py` is superseded** by `07_experiment2_full.py`. It is kept
  for provenance; do not run it.
- **`08_experiment2_tune.py` is a manual harness**, not a search. Its knobs are
  hard-coded constants; edit, run, read, repeat. Its defaults (`SEQ_LEN = 30`)
  are *not* the dissertation configuration (`SEQ_LEN = 45`).
- **Without `torch`, LSTM rows come back empty rather than erroring.** Check for
  `n=0` rows before concluding a model performed badly.
- **`16` needs `NWFP_SURVEY_RAW`.** It reads isotope and grid columns that the
  analysis-ready dataset discards.
- **Negative R² is correct behaviour**, not a bug: R² is unbounded below, and a
  constant predictor applied to a variable series necessarily scores negative.
