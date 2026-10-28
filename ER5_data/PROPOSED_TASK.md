# What should we actually predict?

Catherine's plan — *"each of us experiments with different models so we can compare
performance"* — only works if the task is fixed first and is hard enough that models
differ. I ran the diagnostics on the uploaded data to settle both. All numbers below are
reproducible from `ER5_data/` in a few minutes.

**Short version: predict precipitation. Train on 2020–21, test on 2022.**

---

## 1. Why not temperature — the default first instinct for weather data

Nobody has proposed a target yet, and temperature is where most people would start. It has two separate problems, both fatal for a model comparison.

**It is temporally easy.** Persistence (copy the last value) already explains most of it:

| horizon | +1 h | +3 h | +6 h | +12 h | +24 h |
|---|---|---|---|---|---|
| persistence R² | 0.977 | 0.852 | 0.576 | 0.233 | 0.814 |

At +1 h everything ties at R² ≈ 0.98. The +24 h value *rises* back to 0.81 because the
diurnal cycle makes "same hour yesterday" a strong guess. Only +12 h is genuinely hard, and
there a plain month-by-hour climatology already gets **0.731**.

**It is spatially trivial, which kills the part we care about.** Georgia is 562 km across and
temperature barely decorrelates over that distance:

| separation | 0–25 km | 50–100 km | 150–200 km | 300–500 km |
|---|---|---|---|---|
| temperature r | 0.999 | 0.991 | 0.975 | **0.930** |
| precipitation r | 0.912 | 0.586 | 0.312 | **0.117** |

Every county sees almost the same temperature. Tested directly — predicting temperature 12 h
ahead with ridge regression:

| features | R² |
|---|---|
| own history | 0.8534 |
| own + 5 nearest neighbours | 0.8664 |
| **neighbours only (no own history)** | **0.8528** |

Neighbours add **+0.013**, and neighbours *alone* do as well as own history alone — they are
interchangeable, because they carry the same information. There is no spatial problem to solve.

## 2. Precipitation is the task

Same tests, same protocol. Target: **total precipitation over the next 6 hours**.

| features | R² | RMSE (mm) |
|---|---|---|
| persistence | **−0.268** | — |
| own history | 0.2103 | 2.147 |
| **neighbours only** | **0.2634** | 2.073 |
| own + neighbours | 0.2669 | 2.068 |
| own + neighbours + other 6 variables | **0.3457** | 1.954 |

And as occurrence — **will it rain more than 1 mm in the next 6 h?** (base rate 13.8%):

| features | AUROC | AUPRC |
|---|---|---|
| own history | 0.8282 | 0.5558 |
| neighbours only | 0.8492 | 0.6059 |
| own + neighbours | 0.8493 | 0.6054 |
| own + neighbours + other 6 variables | **0.9294** | **0.7042** |

Three things make this the right task:

1. **Trivial baselines fail.** Persistence is *worse than predicting the mean* (R² = −0.27),
   and a month-by-hour climatology is no better than the mean (R² = −0.015; as an occurrence
   classifier, AUROC 0.60). Anything a model achieves is earned. *(A day-of-year climatology
   looks far worse, −0.82, but that is an artefact of fitting it on two years — a storm on one
   calendar day in 2020 becomes a "prediction" for the same day in 2022. Don't use it.)*
2. **Space genuinely matters.** Neighbours add +0.06 R² and +0.021 AUROC over own history, and
   neighbours *alone* beat own history — the opposite of temperature. Weather moves across the
   state, so upstream counties carry real information.
3. **There is headroom.** Ridge and logistic regression reach R² 0.35 / AUROC 0.93. A model
   that handles the spatial graph, non-linearity and the zero-inflation properly should do
   better — which means the comparison will actually separate methods.

One caveat to carry into the write-up: ERA5 precipitation comes from the reanalysis's own
short-range forecast rather than from assimilated rain-gauge observations, and it is the
least reliable of the eight variables. We would be predicting ERA5's precipitation field,
and should say so rather than claim to forecast observed rainfall.

Note the other six variables give the single biggest jump (+0.08 R², +0.080 AUROC). Water
vapour, cloud cover and wind matter; this is a multivariate problem, not a precipitation-only
autoregression.

## 3. Proposed protocol — freeze this before anyone models

**Data.** `georgia_county_2020_2022.nc`, all 159 counties, 8 variables, hourly.

**Split.** Train 2020–2021 (17,544 h), test 2022 (8,760 h). Strictly chronological — no
shuffling, no random splits. Drop the last 6 training hours, whose targets reach into 2022,
so no test-period value is ever seen in training. Use the last 10% of training as
validation for early stopping.

**Two tasks.**
- **T1 regression** — total mm over the next 6 h. Report RMSE, MAE, R².
- **T2 classification** — > 1 mm in the next 6 h. Report AUROC, AUPRC, Brier. Base rate 13.8%.

T2 is the cleaner comparison (bounded metrics, no outlier sensitivity); T1 is the one a
practitioner wants.

**Baselines everyone must beat** (already computed, above): persistence, hour-of-year
climatology, and own-history ridge/logistic. A model that does not beat the last one is not
doing anything.

**Two evaluation settings.**
- **Temporal** — the 2022 holdout. The main result.
- **Spatial (optional, more interesting)** — hold out whole counties and *forecast* them
  from their neighbours' past and present (not interpolate them at the same instant, which
  is a much easier problem). "Neighbours only" already gets R² 0.263 / AUROC 0.849, so it is feasible,
  and it directly tests the spatial claim. **If we do this, the seven county pairs that share
  an ERA5 grid cell must go in the same fold** (see `DATA_CHECK.md`) — otherwise a county is
  predicted from a byte-identical copy of itself and the result is meaningless.

**Report metrics per county, then average over counties** — not pooled over all rows. Counties
differ a lot (annual rainfall runs 1068–1728 mm) and pooling lets the wet ones dominate.

## 4. Dividing the work

Catherine's split works well once the task is frozen. Suggested families, roughly increasing
in how much they use the spatial structure:

| | model family | uses space how |
|---|---|---|
| 1 | gradient boosting (LightGBM/XGBoost) on lag + neighbour features | hand-built neighbour features |
| 2 | sequence model per county (LSTM / GRU / temporal CNN) | not at all — the temporal-only control |
| 3 | graph neural network (counties as nodes, adjacency from shapefile or k-NN) | learned over the graph |
| 4 | ConvLSTM / spatio-temporal transformer on the 0.25° grid | learned over the grid — note the 152 county cells fill only 44% of an 18 × 19 bounding rectangle, so this needs a mask for the empty cells |
| 5 | classical geostatistics (kriging / Gaussian process) | explicit covariance |

The **temporal-only control (2) is the most important one** — without it we cannot claim the
spatial models are buying anything. Same lesson as the previous phase of this project, where
four separate attempts at a more specialised model all turned out to do nothing once a plain
control was run.

Everyone uses the same split, the same two targets and the same metrics, and reports
per-county scores so results are directly comparable. Paired tests over counties, not over rows.

## 5. Two smaller decisions

**Georgia is fine — no need to redo this for North Carolina.** The original argument for NC was
geographical heterogeneity. Georgia has it: mean temperature correlates −0.936 with latitude,
annual rainfall ranges 1068 mm (Pierce, coastal plain) to 1728 mm (Rabun, Blue Ridge), and the
mountains / piedmont / coastal-plain structure is all present. It also has 159 counties against
NC's 100, so more spatial units. Re-running the Zarr download would cost days for no gain.

**Compute is a non-issue.** The whole dataset is 26,304 × 159 × 8 floats — 128 MB, fits in RAM.
Everything above ran on a laptop in minutes. No cloud credits needed; only the grid-based
models (4) would want a GPU.

---

*Diagnostics produced with `src/task_diagnostics.py`.*
