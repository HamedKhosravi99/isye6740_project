# ISYE 6740 Corrected Follow-up Experiment Summary

**Lead Author:** Valentine Vlasov  
**Project:** ISYE 6740 Computational Data Analysis — Transformer Precipitation Forecasting  
**Hardware Environment:** Dedicated CPU VM (Intel(R) Xeon(R) 6973P-C (2 vCPUs), 7.7 GiB)  
**Evaluation Target:** Horizon $H = 6$ hours, 159 Georgia Counties  
**Actual Evaluation Split:** Independent held-out **2022 `test_common` split** (2022-01-01 05:00:00 to 2022-12-30 20:00:00, 231,504 rows)  
**Source Version:** `https://github.com/HamedKhosravi99/isye6740_project` (branch `wca-transformer`, commit `7190c0673b782d6be8e7b01c26b08d7f8441b767`)  
**Original Checkpoint Provenance:** Checkpoints trained under commit `972fdef75d583d3a5efe8fa710ad7e0d41e522c8`  
- **WCA Best Checkpoint:** SHA-256 `87a78fcc45681cb7a36892575e4dc89ad65ea68940b8201b3d3ce69fb5fae723`  
- **Spatial Best Checkpoint:** SHA-256 `307e4feebaee44e74e1cabe00314f80a220ce00d53a718dc308e358cca212375`  
- **Own-History Best Checkpoint:** SHA-256 `c1077d8c03c244a371c8c0435f7bb2769a42cbad7e866ef8fc25e2f40cc6169b`  

---

## Experiment: What Was Tested and Why

This follow-up investigated whether inter-county spatial communication and physical wind conditioning improve six-hour precipitation forecasting on held-out test data. We specifically tested two nested architectural hypotheses:
1. **Spatial Exchange Hypothesis:** Does allowing inter-county communication via spatial attention improve forecasting accuracy and precipitation occurrence classification over an **own-history control** model (local temporal self-attention alone)?
2. **Physical Wind Conditioning Hypothesis:** Does conditioning spatial attention on wind direction, along-wind displacement, cross-wind displacement, and great-circle distance (**Wind-Conditioned Attention, WCA**) provide any additional predictive skill beyond **ordinary spatial attention**?

### Corrected Protocol and Integrity Measures
This evaluation corrects all prior methodological issues:
- **No Evaluation Leakage:** All frozen models were evaluated strictly on the **2022 `test_common` split** (231,504 rows), completely distinct from 2020–2021 training and validation.
- **Valid Baselines:** Climatology was fitted strictly on the 2020–2021 train split using `src.baselines.climatology` (county × month × UTC hour). Persistence was generated using `src.baselines.persistence` via exact timestamp-aligned historical observations over $(t-6, t]$.
- **Shared Scoring:** Evaluated using the original shared package (`src.score.score` and `src.score.compare`), using 1,000 weekly block-bootstrap resamples (seed 6740). Holm adjustments cover the four headline metrics within each comparison pair, not all comparisons jointly.

---

## Outcome: Numerical Findings

### 1. Headline Benchmark Performance on 2022 `test_common`

| Model Architecture | County RMSE (mm) [95% CI] | Brier Score [95% CI] | AUROC [95% CI] | AUPRC [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| **Ordinary Spatial Attention** | **1.6629** [1.4317, 1.8654] | **0.0611** [0.0485, 0.0733] | **0.9428** [0.9273, 0.9567] | **0.7450** [0.7006, 0.7861] |
| **WCA (Wind-Conditioned)** | **1.6738** [1.4310, 1.8807] | **0.0627** [0.0500, 0.0748] | **0.9415** [0.9255, 0.9558] | **0.7396** [0.6948, 0.7811] |
| **Own-History Control** | **1.7799** [1.5239, 2.0071] | **0.0660** [0.0518, 0.0789] | **0.9326** [0.9158, 0.9482] | **0.7100** [0.6698, 0.7508] |
| **Climatology Baseline** | 2.3965 [2.0826, 2.6883] | 0.1155 [0.0982, 0.1323] | 0.5994 [0.5502, 0.6454] | 0.2355 [0.1853, 0.2956] |
| **Persistence Baseline** | 2.6609 [2.2707, 2.9865] | 0.1445 [0.1165, 0.1730] | 0.6895 [0.6655, 0.7102] | 0.2913 [0.2530, 0.3276] |

### 2. Paired Hypothesis Tests & Conclusions

1. **Spatial Exchange Significantly Improves Forecasts Over Own-History Alone:**
   - **Ordinary Spatial vs. Own:** $\Delta\text{RMSE} = -0.1170$ mm (95% CI: [-0.1642, -0.0667], nominal $p = 0.000004$, Holm $p < 0.001$). Spatial attention outperforms own-history in **156/159 counties (98.1%)**.
   - **WCA vs. Own:** $\Delta\text{RMSE} = -0.1061$ mm (95% CI: [-0.1645, -0.0511], nominal $p = 0.000299$, Holm $p = 0.0009$). $\Delta\text{Brier} = -0.0033$ (Holm $p = 0.0285$). WCA outperforms own-history in **136/159 counties (85.5%)**.
   - **Scientific Result:** Allowing information to flow across counties produces an improvement supported by the shared paired bootstrap for these frozen seed-0 models in both precipitation amount (RMSE) and occurrence classification (AUROC, Brier).

2. **No demonstrated incremental benefit from wind conditioning:**
   - **WCA vs. Ordinary Spatial Attention:**
     - $\Delta\text{RMSE} = +0.0109$ mm (95% CI: [-0.0225, +0.0383], nominal $p = 0.4909$, Holm $p = 0.9248$).
     - $\Delta\text{Brier} = +0.0016$ (95% CI: [+0.0001, +0.0033], nominal $p = 0.0571$, Holm $p = 0.2285$).
     - $\Delta\text{AUROC} = -0.0013$ ($p = 0.3268$).
     - $\Delta\text{AUPRC} = -0.0054$ ($p = 0.3083$).
   - In fact, Ordinary Spatial Attention achieves slightly better point performance across all four headline metrics on the held-out test split (RMSE 1.6629 mm vs. 1.6738 mm; Brier 0.0611 vs. 0.0627). WCA only beats ordinary spatial attention in **65/159 counties (40.9%)**; a majority of counties favor ordinary spatial attention.
   - **Scientific Result:** This experiment provides **no evidence that wind conditioning improves over ordinary spatial attention**. The RMSE confidence interval includes both benefit and harm; equivalence and universal absence of benefit are not established.

---

## Limitations

1. **Validation Selection Regret:**
   WCA was selected based on achieving the lowest validation RMSE (1.3568 mm vs 1.3723 mm on 2021 validation). When evaluated on the held-out 2022 test split, ordinary spatial attention generalized better (1.6629 mm vs 1.6738 mm). This illustrates classic validation selection regret: tuning or picking variants on validation sample noise does not guarantee test superiority.
2. **Single Training Seed ($s=0$):**
   All evaluated checkpoints originate from seed 0. Although the block-bootstrap rigorously accounts for temporal weather autocorrelation, it does not capture stochastic training variability across different neural network initializations.
3. **ERA5 Target and Surface Proxy Simplifications:**
   - Targets represent gridded ERA5 total precipitation, which attenuates localized convective cloudbursts compared to rain gauges.
   - The wind field utilizes surface 10-meter horizontal wind vectors ($u_{10}, v_{10}$) as a proxy for storm motion, ignoring mid-tropospheric steering winds (e.g. 700 hPa / 500 hPa) that govern cloud system advection.
4. **Scope Constraints:**
   To adhere to class project constraints and CPU budgets, choices were kept frozen with no retraining, architecture changes, or additional seeds.

## Import review

Imported 2026-11-10. Transformer point metrics and the aligned 231,504 rows were independently verified from the three saved Parquet files. The occurrence threshold, finite outputs, probability bounds, and county-win counts were checked. Raw weather truth, baseline generation, inference execution, and bootstrap results were not independently rerun during this import. The supplied script scores pre-existing prediction files; it does not itself reproduce model inference or baseline generation. Measured inference runtime is not in the supplied manifest. Original Gemini wording is retained under source/.
