# Role B — gradient boosting, random forest, a tabular foundation model, cold start

Person B's part of [`suggested-plan.md`](../suggested-plan.md): **does information from other
counties help tree models and a tabular foundation model forecast rain 1–24 h ahead, through
which mechanism, and can a county with almost no history be forecast (N2)?** Plus the
instructor's question for boosting and random forest: *how do they fit the data?*

Everything runs on the shared package (`src/data.py`, `src/score.py`) — no private
preprocessing. Test results: [`results/TEST_RESULTS.md`](results/TEST_RESULTS.md).

## Design

| | |
|---|---|
| **Models** | LightGBM (headline), random forest (sklearn), TabICL in context (replaces TabPFN: 3–5× cheaper here at equal context, slightly better on a timing check) |
| **Space variants** | own features only (the no-space control, `tabular(nbr=None)`) · + nearest 5 · + upwind 5 (τ = 6 h) |
| **Targets** | occurrence p(total > H/6 mm) from a classifier; mean amount from a squared-error regressor |
| **Equal budget** | the same configuration list, early-stopping rule and rows for every variant (8 LightGBM configurations, 4 random-forest ones) |
| **Horizons, seeds** | LightGBM: all three variants × 1/3/6/12/24 h × 3 seeds. Random forest: 3 seeds at 6 h, 1 seed elsewhere. TabICL: own vs + nearest, 6 h, 3 context draws shared by both variants |
| **Primary metrics** | Brier (occurrence), RMSE (amount); AUROC / AUPRC alongside |
| **Holm families** | 1 — space (19 contrasts × Brier, RMSE); 2 — cold start (9 contrasts × Brier). Listed in `08c_test_analysis.py` |
| **Test discipline** | every choice made on validation; `08_freeze.py` records all settings and hashes the prediction code; the test jobs refuse to run if anything changed |
| **Compute** | ISyE HTCondor pool (shared home, `condor/`), not a laptop |

**RQ4 (spatial hold-out):** per fold, the configuration is chosen among Stage 1's top three
on validation × that fold's *training* counties only; models train on training counties and
predict the held-out ones (`spatial` files).

**N2 (cold start, H = 6, occurrence):** a county is new when its fold is held out; it has K =
24 / 72 / 168 labelled hours.

| method | uses the K hours | |
|---|---|---|
| G0 | no | the fold's LightGBM, zero-shot |
| G1 | yes | a small correction booster on G0's raw scores (≤ 4 leaves) |
| G1′ | yes | a shrunken intercept shift of G0's log-odds (works when the K hours are all dry) |
| T0 | yes | TabICL, context = the K hours only (descriptive) |
| T1 | yes | TabICL, context = the K hours + 1 000 rows from the 5 nearest training counties' 2020–21 data, excluding ±30 days around the episode |

Pre-registered: G1 − G0, G1′ − G0, T1 − G1 (same information, different family) at each K, with
p-values from a bootstrap over the 12 episodes. Settings tuned at K = 72 on the 13 validation
episodes.

## Test results (2022, run once after the freeze)

Full tables: [`results/TEST_RESULTS.md`](results/TEST_RESULTS.md) and `results/test_*.csv`.
Negative Δ = the with-space model is better. p_holm: Holm within the pre-registered family.

**1. Space helps the trees — at short horizons.** LightGBM, + nearest − own (test_common, 3 seeds):

| horizon | Δ Brier [95 % CI] | p_holm | Δ RMSE mm | p_holm |
|---|---|---|---|---|
| 1 h | −0.0025 [−0.0030, −0.0020] | < 0.0001 | −0.018 | < 0.0001 |
| 3 h | −0.0019 [−0.0024, −0.0014] | < 0.0001 | −0.021 | < 0.0001 |
| 6 h | −0.0014 [−0.0020, −0.0008] | 0.0001 | −0.019 | 0.026 |
| 12 h | −0.0009 [−0.0016, −0.0002] | 0.37 | −0.020 | 0.15 |
| 24 h | −0.0016 [−0.0030, −0.0003] | 0.64 | −0.019 | 0.38 |

At 6 h the other families agree: random forest −0.0013 and TabICL −0.0015 (both p_holm
< 0.0001). Scores at 6 h — LightGBM own / + nearest: Brier 0.0623 / 0.0610, AUROC 0.941 /
0.944, AUPRC 0.735 / 0.746.

**2. Direction does not matter at this resolution.** + upwind − + nearest is never significant
for any model or horizon (all p_holm ≥ 0.24), and on the 83 % of hours where the upwind point
is genuinely upwind the difference is Δ Brier = 0.0000 [−0.0008, 0.0008]. At 12 and 24 h the
upwind gain over own-only vanishes (Δ Brier 0.0000 and +0.0001). The likely reasons: 10 m wind
is a poor proxy for the flow that steers rain, and at 2–4 m/s a 6-h displacement is about two
grid cells — the nearest ring already covers it.

**3. Cold start: abundant data from other counties beats a few local labels.** Brier on the 12
test episodes, episode bootstrap:

| K | G0 zero-shot | G1 correction | G1′ shift | T1 TabICL | T0 TabICL, K only |
|---|---|---|---|---|---|
| 24 h | **0.0612** | 0.0616 | 0.0611 | 0.0666 | 0.160 |
| 72 h | **0.0612** | 0.0619 | 0.0614 | 0.0666 | 0.135 |
| 168 h | **0.0612** | 0.0621 | 0.0616 | 0.0664 | 0.118 |

Pre-registered contrasts: G1 − G0 is *positive* (worse) and grows with K (+0.0004, +0.0007,
+0.0009; p_holm 0.36, 0.05, 0.008); G1′ − G0 is ≈ 0 at every K (p_holm ≥ 0.35); T1 − G1 is
+0.0043 to +0.0050 (p_holm ≤ 0.004) — with the same information, the in-context foundation
model loses to gradient boosting. This is **consistent** with the earlier phase of this
repository (`geotab/`): there, foundation models beat gradient boosting when target labels
were scarce and lost when source data was abundant. In this cold start the source data is
abundant — every county shares the same features, so a model trained on 1.3–1.6 M rows
from the fold's other counties already transfers — and a week of local labels adds noise
rather than skill.

**Closest prior work and what is new (checked against the literature).** TabPFN-TS
([arXiv 2501.02945](https://arxiv.org/abs/2501.02945)) recasts one series' own history as an
in-context regression table; cold-start photovoltaic forecasting
([arXiv 2606.07457](https://arxiv.org/abs/2606.07457)) feeds foundation models a
physics-simulated history. Neither conditions on other locations or compares against a model
trained on other sites. Spatial information enters at prediction time elsewhere: retrieval of
correlated series for zero-shot temperature forecasting at new locations
([arXiv 2510.16695](https://arxiv.org/abs/2510.16695)), Gaussian-process forecasts of daily
precipitation at withheld stations ([arXiv 2602.03609](https://arxiv.org/abs/2602.03609)),
cross-series attention in Chronos-2 ([arXiv 2510.15821](https://arxiv.org/abs/2510.15821)).
We found no study that forecasts hourly precipitation at a held-out location by giving a
tabular foundation model the target's few labelled hours plus rows from the nearest training
locations, against global gradient boosting with and without adaptation on the same hours. Our
result agrees with benchmark evidence that tree ensembles still lead on grouped and large
tabular data ([arXiv 2606.30410](https://arxiv.org/abs/2606.30410)). We claim it for TabICL
with ERA5 inputs only — TabPFN-TS and Chronos-2's cross-learning were not tried.

**4. Unseen counties are only slightly harder (RQ4).** LightGBM at 6 h, spatial hold-out vs
the temporal test: own 0.0630 vs 0.0623, + nearest 0.0619 vs 0.0610 — and space still helps
on held-out counties.

**5. Season (descriptive, not tested).** + nearest − own is largest in winter: Δ Brier
−0.0021 [−0.0035, −0.0009] (DJF) against −0.0012 (MAM), −0.0012 (JJA), −0.0009 (SON), with
overlapping intervals — in line with Person A's N4 hypothesis that local information matters
more in frontal seasons, but not a test of it.

![space by horizon](figures/test_space_by_horizon.png)
![cold start](figures/test_coldstart_by_K.png)

## Explore models (exploratory: seed 0, not pre-registered, outside the Holm families)

`09_explore.py`, run after the core test run with the same protocol inside each job — tune on
validation, freeze (`results/explore_frozen_*.json`), predict the test once. Full tables:
[`results/EXPLORE_RESULTS.md`](results/EXPLORE_RESULTS.md). test_common, 6 h:

| model | Brier own → + nearest | Δ Brier [95 % CI] | AUROC own → + nearest |
|---|---|---|---|
| LightGBM (core, seed 0) | 0.0624 → 0.0611 | −0.0013 [−0.0019, −0.0006] | 0.941 → 0.943 |
| XGBoost | 0.0624 → 0.0609 | −0.0015 [−0.0019, −0.0010] | 0.940 → 0.944 |
| CatBoost | 0.0621 → 0.0607 | −0.0014 [−0.0020, −0.0008] | 0.941 → 0.944 |
| NGBoost (occurrence) | 0.0655 → 0.0643 | −0.0012 [−0.0017, −0.0007] | 0.938 → 0.941 |

- **The space result does not depend on the boosting library**: XGBoost and CatBoost match
  LightGBM to within 0.0004 Brier, and all gain about the same from neighbours.
- **Quantile LightGBM, 80 % intervals** (10th–90th percentile of the 6-h total): coverage 75 %
  with own features and 83 % with neighbours over all test hours, but only 66–68 % of the hours
  with rain above 1 mm — the intervals are too narrow exactly when it rains. Neighbours lower
  the pinball loss of the median and the 90th percentile.
- **NGBoost** (Normal on log1p of the total): its rain probabilities are sound and its 80 %
  intervals over-cover (88 %), but **its mean amount is unusable** (RMSE 16 mm own, 400 mm with
  neighbours, against ~1.7 mm for the trees): with a wide predicted spread, the mean of the
  back-transformed distribution explodes. This was already visible on validation (RMSE 96 and
  159 mm), but the explore job ran straight from validation to the test year without a check in
  between, so it is reported as a failure of this distributional choice rather than re-run on the
  test (a zero-inflated or truncated distribution would be needed).

## Prediction files

In `results/preds/` (Git LFS), for the team's combined table: the core models' `test_common`
files — LightGBM, random forest and TabICL, every horizon and seed — and the LightGBM `spatial`
files (RQ4). Kept on the ISyE copy (`~/isye6740_project/results/preds/`) and available on
request: validation, cold-start (`cold24/72/168`), full-test and explore-model files. NGBoost's
files are not shared — their amount column is the failed mean described above.

## Compute

[`results/COMPUTE.md`](results/COMPUTE.md): every stage with host, CPUs, wall time and memory,
plus model sizes. At least 69 CPU-hours on the ISyE HTCondor pool (some reconnected jobs report
no usage), the analysis and explore models on `isye-castle`, and the first three validation
stages on a laptop before the move. Model sizes at 6 h: LightGBM 114–323 trees of ≤ 31–255
leaves; random forest 200 trees; TabICL 27.6 M / 28.5 M pretrained parameters, used frozen.

## Validation findings (before the test run)

**Space helps, nearest more than upwind.** Honest validation (early stopping on half the
validation weeks, reported on the other half), LightGBM, 6 h:

| contrast | Δ Brier [95 % CI] | Δ AUROC |
|---|---|---|
| + nearest − own | −0.0022 [−0.0037, −0.0007] | +0.0042 |
| + upwind − own | −0.0016 [−0.0025, −0.0008] | +0.0025 |
| + upwind − + nearest | +0.0005 [−0.0004, +0.0014] | −0.0017 |

The same on the 86 % of hours where the upwind point stays inside Georgia — the fallback to
nearest is not why upwind loses. Random forest and TabICL show the same direction (Brier
−0.0018 and −0.0027 for + nearest).

**How the trees fit the data** (figures in `figures/`):

- *Learning curves*: Brier falls from 0.085 (1 % of training origins) to 0.065 (100 %), with
  no plateau yet. The neighbour gain appears only with enough data — at 1–3 % of origins the
  with-space models are no better than own-only.
- *What they use* (TreeSHAP share at 6 h, + nearest model): the other weather variables 65 %,
  neighbours' rain 20 %, own rain 5 %, calendar 6 %, static 4 %. Neighbour rain largely
  replaces own rain (own rain is 23 % in the own-only model). Its share falls with horizon (29 %
  at 1 h → 10 % at 24 h) and is highest in summer (25 % JJA vs 19 % DJF). Random-forest
  grouped permutation agrees: neighbour rain is the most important group.
- *Train vs validation*: early stopping lands at 104–188 trees, where training log loss is
  0.14–0.17 against 0.20–0.21 on validation; beyond it training loss keeps falling while
  validation loss creeps up. The upwind model overfits most (train 0.144 vs val 0.205),
  plausibly because its neighbour set changes every hour.
- *Extremes*: in the wettest decile (observed ~9 mm in 6 h) every model forecasts ~4.5 mm —
  squared-error trees regress heavy rain towards the mean; RMSE is dominated by these rows.

**Cold start (validation, K = 72):** the zero-shot G0 (Brier 0.0647) beat every method that
adapts on the K hours — G1′ 0.0649, G1 0.0652, T1 0.0693, T0 0.142 (34 % of T0 contexts held a
single class). G1 does move the predictions (mean |Δp| 0.013); a few days of local labels add
noise rather than skill on top of a model trained on 1.3–1.6 M rows.

## Reproduce

```bash
python Hamed_Role-B/01_lgbm_val.py          # Stage 1: LightGBM tuning, H = 6, 3 seeds
python Hamed_Role-B/01b_lgbm_horizons.py    # all variants × horizons × seeds
python Hamed_Role-B/02_rf_val.py            # random forest
python Hamed_Role-B/03_fit_diagnostics.py   # how the trees fit the data
python Hamed_Role-B/04_tfm_val.py           # TabICL settings + own vs nearest
python Hamed_Role-B/05_rq4_folds.py         # RQ4 fold models (also N2's G0)
python Hamed_Role-B/06_cold_lgbm.py         # N2 G-methods, tuned on validation
python Hamed_Role-B/07_cold_tabicl.py       # N2 T-methods, tuned on validation
python Hamed_Role-B/08_freeze.py            # freeze; then the single test run:
python Hamed_Role-B/08a_test_trees.py && python Hamed_Role-B/08b_test_tabicl.py && python Hamed_Role-B/08c_test_analysis.py
```

On the ISyE pool: `condor/val.dag` (validation stages) and `condor/test.dag` (freeze → 13
parallel prediction jobs → analysis), submitted with `condor_submit_dag` from `Hamed_Role-B/condor/`.
Packages: `requirements.txt` (pinned; CPU torch). Run torch scripts in their own process —
torch and LightGBM in one process can deadlock on macOS.
