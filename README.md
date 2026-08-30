# AI for Carbon Budgeting in UK Grassland Farming Systems

Code and data for an MSc dissertation that builds a farm-scale carbon budget for the
**North Wyke Farm Platform** using machine learning, and compares it against the
emission-factor method used in national greenhouse gas reporting.

---

## What problem this code solves

A farm gains and loses carbon by three routes: exchange with the **air** as the grass
photosynthesises and the soil and livestock respire; export in **water** as carbon
dissolved in drainage; and change in the **soil store** itself. National inventories
estimate all of this by multiplying a constant emission factor by activity data such
as hectares or head of livestock. That works for a national annual total, but it
carries no weather and no soil state, so it cannot answer a question like *what did
this farm do this month*.

This code asks whether models learned from a densely instrumented farm can do better.
It reads the farm's sensor records, turns them into daily tables, fits several
families of model to each carbon route, scores them against the emission-factor
method on the same days, and assembles the three routes into an annual budget.

---

## How the code works

The pipeline runs in three stages, and each stage writes files the next one reads.

**Stage 1 — assembly.** Raw exports from the farm's data portal arrive as one CSV per
year per measurement family. Scripts `01`–`03` and `10` concatenate them, drop
records the instruments flagged as unreliable, place everything on a strict regular
time grid so that gaps become explicit rather than implied by missing rows, and save
the result as Parquet files in `data/`. Those files are **already included**, so this
stage does not need to be run.

**Stage 2 — preparation.** Sensors fail, and a day with too few valid readings cannot
be trusted. Script `06a` fills short gaps in the gas records by borrowing the flux
measured under similar weather at the same time of day, and longer gaps with a random
forest trained on the full set of biophysical variables. Every filled value carries a
flag saying so. Scripts `04` and `06b` then aggregate to daily resolution and build
the predictors: weather variables, an index of how wet the soil has been recently,
sine-and-cosine day of year so that seasonality has no discontinuity at New Year,
days since the last fertiliser application, and the recent history of the flux
itself.

**Stage 3 — experiments.** Each script fits its models, scores them, and writes a CSV
of metrics plus the figures that appear in the dissertation.

| Script | What it does |
|---|---|
| `07` | Predicts daily carbon dioxide and methane flux; compares four model families against the emission-factor benchmark |
| `09` | Reconstructs a water-quality signal across a year-long sensor outage |
| `11` | Attributes soil carbon variation to its drivers and reports which ones the model actually used |
| `12` | Combines the three routes into an annual budget and runs management scenarios |
| `13` | Converts point predictions into prediction intervals with guaranteed coverage |
| `14` | Implements the emission-factor benchmark from the IPCC guidelines |
| `15` | Tests whether accuracy is limited by how much training data there is, or by its quality |
| `16` | Tests eight candidate explanations for an anomalous jump in the soil carbon record |

---

## Three rules the code enforces

These choices determine whether the numbers mean anything, so they are worth stating
plainly.

**Filled-in values are never used to score a model.** Gap-filled numbers are
themselves model output, so scoring against them measures how well two models agree
rather than how well either matches reality. They are used to build predictors and to
sum annual totals, but every accuracy figure reported is computed on measured days
only.

**Data are never split at random.** Two consecutive days of weather are nearly
identical, so a random split puts near-copies of the same day on both sides and
flatters the result. The code always holds out whole time blocks instead: a whole
later year, or a whole survey campaign.

**Soil carbon is never predicted from other measures of soil carbon.** Soil organic
matter and total nitrogen are measured alongside soil carbon and track it closely.
Feeding them in produces an impressive-looking score that says nothing, because it is
carbon predicting carbon. They are excluded, and the cost of excluding them is
reported.

---

## Getting started

```bash
pip install -r requirements.txt
cd code
export NWFP_OUT=../data NWFP_RES=../results NWFP_FIG=../figures
export NWFP_SURVEY_RAW=../data/raw_surveys

python 13_conformal_uncertainty.py
```

That last command is a self-check. It takes about twenty seconds and must print
`R2: 0.3810…`; if it does, the environment and the data are both correct. Then run
the rest in order — the full sequence is in `DEVELOPER.md`.

---

## What is in the repository

```
code/       the analysis scripts, numbered in run order
data/       the prepared datasets every experiment reads, plus the soil survey records
results/    one CSV per experiment; every number quoted in the dissertation is here
figures/    every figure in the dissertation
```

The raw portal exports are not included: they run to hundreds of megabytes and are
available under academic registration from the North Wyke Farm Platform data portal.
The prepared datasets in `data/` are what the experiments actually need.

`DEVELOPER.md` covers where to change each behaviour, what the dependencies are, and
how to get the pipeline running on a machine that has never seen it.
