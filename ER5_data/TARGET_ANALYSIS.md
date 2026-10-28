# Initial analysis: candidate prediction targets

An initial look at which variable in the ERA5 county data makes a workable prediction target,
and whether neighbouring counties carry information. Everything here is reproducible with
`python src/task_diagnostics.py` (a few minutes on a laptop). No target has been chosen; this
is the evidence.

## Models used

All simple, deliberately. The point is to measure the task, not to win it.

| model | details |
|---|---|
| **Persistence** | prediction = the most recent observed value (or, for the 6-h total, the previous 6-h total) |
| **Climatology** | per-county mean by month × hour, fit on 2020–21 only |
| **Ridge regression** | `sklearn.linear_model.Ridge(alpha=1.0)`, one model per county, for continuous targets |
| **Logistic regression** | `sklearn.linear_model.LogisticRegression(max_iter=600)`, features standardised on train, one model per county, for occurrence |

**Features**, depending on the configuration tested:

- *own history* — the target variable at lags 0, 1, 2, 3, 6, 12, 24 h
- *neighbours* — the 5 nearest counties by haversine distance between centroids, each at lags 0, 1, 3, 6 h
- *other variables* — the remaining six ERA5 variables for the same county, at lags 0 and 6 h

**Split.** Train on 2020–2021, test on 2022, strictly chronological. Metrics are computed on
the pooled 2022 predictions across all 159 counties.

## 1. Temperature

**Persistence R² by forecast horizon**

| +1 h | +3 h | +6 h | +12 h | +24 h | +48 h | +72 h |
|---|---|---|---|---|---|---|
| 0.977 | 0.852 | 0.576 | 0.233 | 0.814 | 0.665 | 0.598 |

Persistence explains almost everything at short horizons. The recovery at +24 h is the
diurnal cycle: "same hour yesterday" is a strong predictor. Month-by-hour climatology on 2022
scores R² = 0.731.

**Spatial correlation between counties, by separation**

| 0–25 km | 50–100 km | 100–150 km | 150–200 km | 300–500 km |
|---|---|---|---|---|
| 0.999 | 0.991 | 0.983 | 0.975 | 0.930 |

Georgia is 562 km across at its widest county-to-county distance; temperature barely
decorrelates over that span.

**Ridge regression, 12 h ahead**

| features | R² |
|---|---|
| own history | 0.8534 |
| own history + 5 neighbours | 0.8664 |
| neighbours only | 0.8528 |

Neighbours add +0.013 over own history, and neighbours alone match own history alone.

## 2. Precipitation

Target: total precipitation over the next 6 hours, in mm. 54.1% of hourly cells are exactly
zero; the 6-h total exceeds 1 mm in 13.8% of samples.

**Spatial correlation between counties, by separation**

| 0–25 km | 50–100 km | 100–150 km | 150–200 km | 300–500 km |
|---|---|---|---|---|
| 0.912 | 0.586 | 0.414 | 0.312 | 0.117 |

**Regression, 6-h total**

| model / features | R² | RMSE (mm) |
|---|---|---|
| persistence | −0.268 | — |
| climatology (month × hour, per county) | −0.015 | — |
| ridge — own history | 0.2103 | 2.147 |
| ridge — neighbours only | 0.2634 | 2.073 |
| ridge — own history + neighbours | 0.2669 | 2.068 |
| ridge — own + neighbours + other 6 variables | 0.3457 | 1.954 |

**Occurrence, > 1 mm in the next 6 h** (base rate 0.138)

| model / features | AUROC | AUPRC |
|---|---|---|
| climatology (month × hour, per county) | 0.600 | — |
| logistic — own history | 0.8282 | 0.5558 |
| logistic — neighbours only | 0.8492 | 0.6059 |
| logistic — own history + neighbours | 0.8493 | 0.6054 |
| logistic — own + neighbours + other 6 variables | 0.9294 | 0.7042 |

## 3. Cloud cover (for reference)

Persistence R²: 0.856 at +1 h, 0.288 at +6 h, negative from +12 h. Spatial correlation
0.982 at 0–25 km falling to 0.476 at 300–500 km — between temperature and precipitation.

## 4. What the numbers show

- For **temperature**, persistence is near-perfect at short horizons and neighbouring counties
  carry the same information as a county's own history. Models would be hard to tell apart,
  and spatial structure contributes little.
- For **precipitation**, persistence and climatology are no better than predicting the mean,
  neighbours alone outperform own history, and the simple linear models stop at R² ≈ 0.35 /
  AUROC ≈ 0.93. There is both a spatial signal and room above the linear baseline.
- The other six variables give the single largest improvement for precipitation (+0.08 R²,
  +0.080 AUROC over own + neighbours).

## 5. Things observed along the way

- **Georgia's geographic heterogeneity** is present in the data: mean temperature correlates
  −0.936 with latitude, and annual rainfall ranges from 1068 mm (Pierce, coastal plain) to
  1728 mm (Rabun, Blue Ridge).
- **Compute is small.** The full dataset is 26,304 × 159 × 8 floats, about 128 MB; everything
  above ran on a laptop in minutes.
- **Seven county pairs share an ERA5 grid cell** and have identical series (see
  `DATA_CHECK.md`). Any scheme that holds out counties would need to keep each pair together.
- **The 152 occupied grid cells fill 44%** of an 18 × 19 bounding rectangle, relevant to any
  model that wants a regular 2-D grid.
- **ERA5 precipitation** is produced by the reanalysis's short-range forecast rather than
  assimilated from rain gauges, and is generally considered the least reliable of these
  eight variables.
- **A day-of-year climatology** fit on two years scores −0.82 on precipitation — far worse
  than the mean — because one calendar day's storm in 2020 becomes a "prediction" for the
  same day in 2022. The month × hour version above is the fairer baseline.
- With a 6-h target, the last 6 training hours have targets that reach into 2022; these were
  not removed in the diagnostics above (negligible effect, noted for completeness).
