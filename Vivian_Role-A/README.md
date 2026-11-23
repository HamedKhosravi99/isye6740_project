# Role A — regions, regimes, and local vs global information (N4)

Person A's part of [`suggested-plan.md`](../suggested-plan.md): the unsupervised-learning pillar
(EOF/PCA, spectral clustering, Gaussian mixtures) and the question behind **N4 / RQ5** — *is the
useful information from other counties local or global, and does that change with season?* —
plus the quick baselines and the RQ1 section.

Everything runs on the shared package (`src/data.py`, `src/score.py`); no private preprocessing.
Full test tables: [`results/RESULTS_test_common.md`](results/RESULTS_test_common.md).

## What we found (2022 test, run once after the freeze)

1. **Both kinds of spatial information help, at different ranges of lead time.** Rain at the
   five nearest cells helps most at 1 h and is gone by 12 h. Statewide information helps at
   every horizon and takes over from 3 h. At 6 h and beyond, local rain adds nothing once the
   statewide summary is in.
2. **The useful "global" information is the statewide rain field, not the weather regime.**
   Regimes and the statewide non-precipitation state add nothing to a county's own eight
   variables in the boosted model; ten numbers summarising where it is raining across Georgia
   account for all of the gain.
3. **The season hypothesis is not supported.** The plan expected global information to matter
   more in summer. Both kinds help *more in winter*; in summer neither helps much.
4. **Regimes are the other variables, compressed** — the risk the plan flagged. Twelve regime
   probabilities recover about 40 % of what the county's own seven other variables give a
   rain-only model, and nothing on top of them. They are still useful as a *gate*: a
   regime-gated mixture of linear experts beats the single linear model up to 12 h.
5. **A rank-20 model is competitive on amount.** Forecasting 20 EOF scores of the rain field and
   reconstructing all 159 counties beats the per-county linear control on RMSE at 1–6 h, without
   ever looking at an individual county's history.
6. **On counties never trained on, space still helps, global information less so.** With
   own-history inputs an unseen county is as easy as a seen one; the local gain mostly carries
   over; the global gain is less than half as large.
7. **Learned regions are geography.** Nine regions learned from rain explain the between-county
   rain pattern better than NOAA's nine climate divisions on held-out weeks, but no better than
   nine regions drawn from latitude and longitude alone.

---

## Design

Every fitted statistic (seasonal-diurnal cycle, standardisation, EOFs, Gaussian mixtures, model
weights) uses the train split only, and every input at origin t uses data at or before t.

| | |
|---|---|
| **No-space control** ("own") | the county's own eight variables, calendar and static fields — the shared `tabular(nbr=None)` |
| **Local input** | rain at the five nearest grid cells, lags 0, 1, 3, 6 h — the shared `tabular(nbr="nearest")` |
| **Global input** | the same numbers for every county: 12 regime probabilities; the leading 20 EOF scores of the statewide non-precipitation state at the origin and 6 h earlier; the leading 10 EOF scores of the statewide rain field at lags 0, 1, 3, 6 h |
| **N4 contrast** | own · + local · + global · + both, with **one fixed model** so that a difference between variants is a difference in inputs. Run twice: boosted trees with a single configuration (scikit-learn histogram gradient boosting; only the number of trees adapts, by early stopping on validation) and a pooled linear model (logistic regression for occurrence, ridge for amount) |
| **Regimes** | Gaussian mixture (full covariance) on the leading EOFs of the statewide non-precipitation state (7 variables × 152 distinct grid cells) at the origin. Rain is never an input. State form, number of EOFs and number of regimes chosen on validation |
| **Regime models** | linear model + regime probabilities; regime-gated mixture of experts (one linear model per regime, mixed by the regime probabilities) |
| **Low-rank model** | 20 EOF scores of the hourly rain field + 10 of the state → VAR(3) iterated H steps → forecast scores × EOF patterns = all county totals; a per-county logistic readout of the same forecast gives occurrence |
| **Baselines** | persistence, 24-h persistence, month × hour climatology, rate persistence, Lagrangian persistence |
| **Horizons, seeds** | every model at 1, 3, 6, 12, 24 h. Boosted own / local / global / both: 3 seeds at every horizon. Linear, mixture and low-rank models are deterministic |
| **Primary metrics** | Brier (occurrence) and RMSE (amount); AUROC, AUPRC alongside. Per county, then averaged; weekly block bootstrap |
| **Test discipline** | every choice made on validation; `07_freeze.py` records the settings, the pre-registered contrasts and a hash of the prediction code; the test scripts refuse to run if anything changed. The test year was predicted once |

Two controls keep N4 honest:

- **Regime vs raw variables** — a ladder at 6 h from the county's own rain history: + regimes,
  + state EOF scores, + the county's own other variables (= the control), then the control +
  regimes / + state EOFs / + statewide rain EOFs, one at a time.
- **Local vs global is not rain vs non-rain** — the local input is neighbours' *rain*, so the
  global input includes a statewide *rain* summary as well as the non-precipitation state.

**Pre-registered contrasts** (in `results/frozen.json`; Holm within each family):
(1) N4 with boosted trees at each horizon — local − own, global − own, both − local,
both − global, on Brier and RMSE (40 tests); (2) the season hypothesis — the relative Brier gain
in JJA minus that in DJF, for local and for global, at each horizon (10 tests); (3) own +
regimes, mixture of experts and low-rank, each against the linear control, at each horizon
(30 tests). Everything else is descriptive.

---

## Results

`test_common` (2022, 4 origins a day, 231 504 rows per file). Negative Δ = the first model is
better. Intervals: 95 % block bootstrap. "Gain" is the relative reduction of Brier against the
control.

### 1. Local and global information, by horizon (boosted trees, 3 seeds — family 1)

| horizon | + local − own: Δ Brier [95 % CI] | gain | p_holm | + global − own: Δ Brier [95 % CI] | gain | p_holm |
|---|---|---|---|---|---|---|
| 1 h | −0.0026 [−0.0031, −0.0021] | 7.2 % | < 0.0001 | −0.0013 [−0.0017, −0.0009] | 3.6 % | < 0.0001 |
| 3 h | −0.0021 [−0.0026, −0.0017] | 4.3 % | < 0.0001 | −0.0030 [−0.0040, −0.0021] | 6.1 % | < 0.0001 |
| 6 h | −0.0012 [−0.0016, −0.0008] | 1.8 % | < 0.0001 | −0.0031 [−0.0044, −0.0019] | 4.9 % | < 0.0001 |
| 12 h | −0.0006 [−0.0012, −0.0000] | 0.7 % | 0.51 | −0.0030 [−0.0054, −0.0009] | 3.5 % | 0.14 |
| 24 h | −0.0006 [−0.0015, +0.0003] | 0.5 % | 1.00 | −0.0081 [−0.0124, −0.0042] | 6.8 % | 0.003 |

Does each add to the other?

| horizon | local on top of global (both − global): Δ Brier | p_holm | global on top of local (both − local): Δ Brier | p_holm |
|---|---|---|---|---|
| 1 h | −0.0016 [−0.0019, −0.0012] | < 0.0001 | −0.0002 [−0.0005, −0.0000] | 0.51 |
| 3 h | −0.0009 [−0.0013, −0.0005] | 0.0001 | −0.0018 [−0.0025, −0.0011] | < 0.0001 |
| 6 h | +0.0000 [−0.0004, +0.0004] | 1.00 | −0.0019 [−0.0029, −0.0009] | 0.005 |
| 12 h | −0.0002 [−0.0008, +0.0003] | 1.00 | −0.0026 [−0.0048, −0.0007] | 0.18 |
| 24 h | +0.0002 [−0.0008, +0.0014] | 1.00 | −0.0073 [−0.0119, −0.0032] | 0.023 |

- At 1 h the nearest cells carry what matters and the statewide summary adds nothing to them;
  from 6 h it is the reverse. The two cross between 1 and 3 h.
- For the **amount**, global − own is significant at every horizon (Δ RMSE −0.010, −0.036,
  −0.073, −0.167, −0.216 mm at 1 → 24 h; p_holm 0.002–0.013); local − own only at 1 and 3 h
  (−0.017 and −0.024 mm).
- The linear model tells the same story (gain at 1 / 3 / 6 / 12 / 24 h — local: 6.7, 4.5, 2.3,
  0.7, 0.3 %; global: 2.5, 5.0, 5.1, 2.9, 3.6 %), so the result does not depend on the model
  class.
- Cross-check with Role B: our boosted own / + local at 6 h score Brier 0.0628 / 0.0616 against
  LightGBM's 0.0623 / 0.0610, and the local gain is the same (−0.0012 here, −0.0014 there).

![N4 gain by season and horizon](figures/n4_gain_by_season_test_common.png)

### 2. Season (family 2)

Relative Brier gain over the control, boosted trees, %:

| | 1 h | 3 h | 6 h | 12 h | 24 h |
|---|---|---|---|---|---|
| **+ local** — DJF | 8.1 | 6.6 | 3.8 | 0.8 | 0.6 |
| MAM | 7.7 | 4.5 | 1.9 | 0.9 | 0.2 |
| JJA | 6.4 | 3.0 | 1.3 | 0.9 | 1.0 |
| SON | 7.8 | 5.4 | 1.2 | −0.1 | −0.3 |
| **+ global** — DJF | 5.8 | 10.7 | 6.9 | 4.3 | 12.6 |
| MAM | 3.3 | 6.0 | 3.6 | 5.4 | 10.1 |
| JJA | 2.5 | 4.7 | 4.7 | 3.5 | 2.3 |
| SON | 4.7 | 5.8 | 5.1 | 0.2 | 4.9 |

- **Local, JJA − DJF:** smaller in summer at 1, 3 and 6 h (−1.7, −3.6, −2.5 points); significant
  after Holm at 3 h only (p_holm 0.007). This part of the hypothesis — local matters more in
  the frontal season — holds at short range.
- **Global, JJA − DJF:** also *smaller* in summer at every horizon (−3.3, −6.1, −2.2, −0.8,
  −10.3 points) — the opposite of the hypothesis — and none is significant after Holm
  (smallest p_holm 0.13). One year gives 13 weeks per season; these intervals are wide.
- The spatial structure does change with season (section 7): summer rain is less organised.
  That makes summer rain harder to forecast from anywhere (control Brier at 6 h: 0.113 in JJA
  against 0.041–0.053 in the other seasons), rather than shifting the balance towards global
  information.

### 3. What inside "global" carries the gain? (6 h, descriptive)

| inputs | linear: Brier | Δ vs control [95 % CI] | boosted: Brier | Δ vs control [95 % CI] |
|---|---|---|---|---|
| own rain history only | 0.0841 | | 0.0745 | |
| own rain + regimes | 0.0775 | | 0.0696 | |
| own rain + state EOFs | 0.0734 | | 0.0661 | |
| **all own variables (control)** | **0.0668** | | **0.0628** | |
| control + regimes | 0.0662 | −0.0006 [−0.0014, +0.0002] | 0.0641 | +0.0013 [+0.0004, +0.0024] |
| control + state EOFs | 0.0659 | −0.0009 [−0.0017, −0.0001] | 0.0633 | +0.0005 [−0.0007, +0.0018] |
| control + statewide rain EOFs | 0.0647 | −0.0021 [−0.0030, −0.0011] | 0.0594 | −0.0034 [−0.0046, −0.0024] |
| control + all global | 0.0634 | −0.0034 [−0.0047, −0.0022] | 0.0597 | −0.0031 [−0.0044, −0.0019] |
| control + nearest-5 rain | 0.0652 | −0.0016 [−0.0020, −0.0012] | 0.0616 | −0.0012 [−0.0016, −0.0008] |
| control + local + global | 0.0626 | −0.0042 [−0.0055, −0.0029] | 0.0597 | −0.0031 [−0.0043, −0.0019] |

- Given only a county's rain history, regimes help a lot (they recover 38 % of the gap to the
  control in the linear model, 42 % in the boosted one; the state EOFs 62 % and 73 %). Given the
  county's own other variables they add nothing — in the boosted model they make it slightly
  worse. **The regime is a compressed copy of information the county already has.**
- The statewide *rain* summary is what helps: on its own it gives the boosted model the whole
  global gain. So "global" in finding 1 means *where it is raining across the state*, a coarser
  and farther-reaching view than the nearest ring of cells. At 3 m/s near the surface (faster
  aloft) rain six hours away is several cells away, beyond the nearest five.
- Where it helps: at 6 h the global gain averages 2.1 % in the western third of the state and
  5.9 % elsewhere. When it rains the wind is from the south to south-west (RQ1 section), so western counties
  have less of Georgia upstream of them.

![ladder](figures/ladder_test_common.png)
![gain map](figures/n4_gain_map_test_common.png)

### 4. Regime models and the low-rank model against the linear control (family 3)

| model − linear control | | 1 h | 3 h | 6 h | 12 h | 24 h |
|---|---|---|---|---|---|---|
| + regime probabilities | Δ Brier | −0.0000 | −0.0002 | −0.0006 | −0.0009 | −0.0018 |
| | Δ RMSE mm | −0.001 \* | −0.005 \* | −0.016 | −0.022 | +0.008 |
| regime mixture of experts | Δ Brier | −0.0011 \* | −0.0021 \* | −0.0027 \* | −0.0014 | +0.0004 |
| | Δ RMSE mm | −0.014 \* | −0.057 \* | −0.123 \* | −0.164 \* | −0.064 |
| low-rank (EOF + VAR) | Δ Brier | +0.0001 | −0.0019 | +0.0004 | +0.0017 | −0.0007 |
| | Δ RMSE mm | −0.040 \* | −0.101 \* | −0.114 \* | −0.075 | −0.104 |

\* p_holm < 0.05 within the family of 30.

- **Regimes as features** do almost nothing; **regimes as a gate** do: one linear model per
  regime cuts the squared error by 7–13 % up to 12 h. Since regimes carry no new information
  (section 3), this is the mixture supplying non-linearity the single linear model lacks —
  boosted trees get there on their own and gain nothing from regimes.
- **Low-rank model.** 20 rain patterns and 10 state patterns, forecast by a VAR and mapped back
  to counties, beat the per-county linear control on amount at 1–6 h (squared error −20 %,
  −18 %, −12 %) and match it on occurrence. The truncation is not what limits it: rebuilding the
  6-h totals from the *true* future scores of 20 EOFs would give RMSE 0.53 mm on validation
  (0.72 mm with 10) against 1.49 mm for the forecast — the error is in the dynamics, not the
  rank.

### 5. Scores at 6 h and the floor

| model | Brier | AUROC | AUPRC | RMSE mm |
|---|---|---|---|---|
| persistence | 0.1445 | 0.690 | 0.291 | 2.661 |
| 24-h persistence | 0.1999 | 0.577 | 0.174 | 3.218 |
| month × hour climatology | 0.1155 | 0.599 | 0.236 | 2.397 |
| rate persistence (6 × last hour) | 0.1075 | 0.712 | 0.372 | 2.960 |
| Lagrangian persistence (α = 4) | 0.1105 | 0.719 | 0.370 | 2.729 |
| linear, own (control) | 0.0668 | 0.931 | 0.701 | 1.898 |
| linear, + local + global | 0.0626 | 0.941 | 0.734 | 1.795 |
| regime mixture of experts | 0.0641 | 0.936 | 0.720 | 1.775 |
| low-rank (EOF + VAR) | 0.0672 | 0.929 | 0.698 | 1.784 |
| boosted, own (control) | 0.0628 | 0.940 | 0.732 | 1.757 |
| boosted, + local | 0.0616 | 0.942 | 0.741 | 1.740 |
| boosted, + global | 0.0597 | 0.948 | 0.758 | 1.684 |
| boosted, + local + global | 0.0597 | 0.947 | 0.757 | 1.682 |

- No baseline is close: persistence is worse than climatology from 3 h on.
- **Lagrangian persistence** moves the last hourly rain field downwind with α × the 10 m wind.
  Motion helps the amount (RMSE 2.73 against 2.96 for the same field left in place) but not
  occurrence, and validation wanted α = 4 — the 10 m wind is far slower than whatever steers
  the rain. Consistent with Role B's finding that upwind neighbours are no better than nearest
  ones.
- The linear models' amounts are biased high (+0.19 to +0.21 mm at 6 h): a ridge fit clipped at
  zero. The boosted models are nearly unbiased (+0.02 mm) and better calibrated (ECE 0.007–0.011
  against 0.015–0.017).

- **Worst county and seed spread** (6 h; `results/worst_county_seed_sd_6h_test_common.csv`).
  The hardest county for occurrence is on the coast — Chatham (Savannah) for every model but the
  linear control (McIntosh) — with Brier 0.083–0.085 for the boosted and linear models and 0.093
  for the low-rank one. Spatial inputs do not help there (boosted own 0.0832, + both 0.0853):
  a coastal county has no neighbours on its seaward side. For the amount the worst county is in
  the mountains (White, RMSE 2.31–2.54 mm; Screven for the two global variants, 2.29 mm). The
  spread between the three boosted seeds is 0.0001–0.0004 Brier and 0.006–0.019 mm RMSE, well
  below the local and global effects in section 1.

![skill by horizon](figures/horizon_skill_test_common.png)

### 6. Counties never trained on (RQ4)

Boosted trees, 6 h, seed 0: trained on each spatial fold's training counties, predicting the
held-out latitude band. Held-out labels are never used; held-out inputs are, as the shared
protocol allows (their own history, and their cells in the statewide EOFs).

| variant | Brier, held-out counties | Brier, ordinary test (same seed) | held-out: Δ vs own [95 % CI] |
|---|---|---|---|
| own (control) | 0.0632 | 0.0633 | |
| + local | 0.0623 | 0.0617 | −0.0009 [−0.0014, −0.0004] |
| + global | 0.0618 | 0.0595 | −0.0014 [−0.0027, −0.0003] |
| + local + global | 0.0615 | 0.0597 | −0.0017 [−0.0027, −0.0007] |

- **An unseen county is no harder than a seen one** when the model uses only the county's own
  variables (0.0632 against 0.0633) — the same conclusion as Role B.
- **Space still helps on unseen counties, but the global gain is less than half as large**
  (−0.0014 against −0.0038). The statewide summary is the same for every county, so using it
  means learning how each location responds to it, and that mapping transfers less well to a
  latitude band the model never saw. Local rain transfers better (−0.0009 against −0.0016) —
  "my neighbours are wet" means the same thing everywhere.
- Descriptive (one seed, not in a Holm family).

---

## 7. Regions

6-h rain totals (log1p, seasonal-diurnal mean removed) on the 152 distinct grid cells, train
split. All methods asked for nine regions. "val R²" is measured on the validation weeks: the
share of the between-county variance that the mean of a county's region (leaving that county
out) explains. "Stability" is the mean ARI between the map and maps re-learned from resampled
training weeks.

| method | ARI vs NOAA | regions in one piece | val R² | stability |
|---|---|---|---|---|
| NOAA climate divisions | 1.00 | 9 / 9 | 0.557 | |
| spectral clustering (correlation graph) | 0.42 | 9 / 9 | 0.603 | 0.82 |
| k-means on EOF loadings | 0.40 | 9 / 9 | **0.615** | 0.80 |
| Gaussian mixture on EOF loadings | 0.41 | 9 / 9 | 0.600 | 0.75 |
| Ward, touching counties only | 0.39 | 9 / 9 | 0.602 | 0.65 |
| k-means on latitude / longitude only | 0.49 | 8 / 9 | 0.604 | |

- **Learned regions beat NOAA's divisions but not plain geography.** Regions learned from rain
  explain 60–62 % of the between-county pattern on held-out weeks against 56 % for NOAA's
  divisions — and 60 % for nine regions made from coordinates alone. At every number of regions
  from 2 to 15 the rain-learned and location-only curves coincide
  ([`figures/regions_by_k.png`](figures/regions_by_k.png)). Rain correlation in Georgia is,
  to a good approximation, a function of distance; the rain data hold no hidden regional
  boundaries that distance would miss.
- The methods agree moderately with each other (ARI 0.48–0.70) and only modestly with NOAA
  (0.39–0.42): the leading EOFs are a statewide mean (57 %), a north-west / south-east gradient
  (17 %) and smaller dipoles, a smooth field that can be cut into nine pieces in several
  equally good ways.
- **Season changes the structure.** In summer rain is far less organised:

| | DJF | MAM | JJA | SON |
|---|---|---|---|---|
| correlation at 100–150 km | 0.79 | 0.73 | **0.55** | 0.75 |
| e-folding distance of the correlation (km) | 223 | 260 | **177** | 306 |
| variance in the leading EOF | 63 % | 60 % | **43 %** | 63 % |
| EOFs needed for 80 % of the variance | 2 | 3 | **7** | 3 |

  Maps learned in different seasons agree only moderately (ARI 0.32–0.59).

![regions](figures/regions_methods.png)
![seasonal regions](figures/regions_seasons.png)
![EOFs](figures/regions_eofs.png)

**For Persons D and E:** [`artefacts/regions_learned.json`](artefacts/regions_learned.json) —
k-means on EOF loadings, chosen as the highest val R² among maps whose nine regions are each
one connected piece — in the layout of `data/spatial/regions_noaa.json`, plus one map per
season. Given the result above, expect them to behave like NOAA's divisions rather than better.

```python
import sys; sys.path.insert(0, "Vivian_Role-A")
from artefacts import learned_regions, regime_table
r = learned_regions()          # same dict as src.spatial.regions(); learned_regions("JJA") for a season
g = regime_table()             # post [T, 12] regime probabilities per hour; index with d["origin_idx"]
```

## 8. Regime catalogue

Selected on validation (`results/regime_selection_val.csv`): raw z-scored state, 5 EOFs, 12
regimes. Numbered from wettest to driest. Train split, hard assignment:

| regime | share of hours | P(> 1 mm in 6 h) | when | column water vapour anomaly (kg m⁻²) | pressure anomaly (hPa) | mean 10 m wind from | description |
|---|---|---|---|---|---|---|---|
| 0 | 4 % | 0.55 | winter, spring | +11.0 | −9.2 | S, 3.9 m/s | warm, very moist southerly flow ahead of a low — frontal rain |
| 1 | 6 % | 0.44 | winter, spring | +5.1 | −1.5 | ENE, 1.6 m/s | cool, moist easterly flow — overrunning rain |
| 2 | 9 % | 0.38 | summer, autumn | +9.4 | −0.4 | SE, 1.5 m/s | humid tropical air |
| 3 | 9 % | 0.28 | summer | +5.7 | −2.0 | WSW, 1.5 m/s | humid summer afternoons |
| 4 | 12 % | 0.18 | spring, winter | +7.2 | +1.1 | SSW, 1.1 m/s | warm, moist return flow |
| 5 | 5 % | 0.16 | summer (96 %) | −1.1 | +3.1 | weak | summer high pressure |
| 6 | 13 % | 0.07 | summer, autumn | −3.4 | −1.2 | calm | drier summer air |
| 7 | 12 % | 0.05 | winter, spring | −2.7 | −3.1 | W, 2.3 m/s | behind a front, drying |
| 8 | 5 % | 0.05 | autumn | −2.0 | +3.9 | ENE, 2.8 m/s | autumn high, north-easterly flow |
| 9 | 8 % | 0.04 | winter, spring | −5.7 | +5.4 | E, 2.0 m/s | cool, dry high pressure |
| 10 | 10 % | 0.00 | all but summer | −8.7 | −0.7 | WNW, 1.8 m/s | dry north-westerly flow |
| 11 | 6 % | 0.00 | winter | −12.0 | +4.8 | NNW, 2.2 m/s | cold, very dry air after a front |

- The chance of rain runs from 0.00 to 0.55 across regimes (0.16 over all hours), from
  variables that do not include rain.
- Regimes last: the hour-to-hour probability of staying is 0.88–0.93 (mean run 8–14 h).
- They depend on the mixture's random start (ARI 0.50–0.60 between seeds): the state is a
  continuum and the mixture slices it; the catalogue is one reasonable slicing, not a set of
  natural classes.
- Selection: with the county's own rain history alone, adding regimes moves validation Brier
  from 0.0841 to 0.0756; with all own variables, from 0.0686 to 0.0676, less than the spread
  between configurations — which is why the selection used the first criterion.

![regime composites](figures/regime_composites.png)
![regime summary](figures/regime_summary.png)

---

## RQ1 — why precipitation rather than temperature? (report section)

*Evidence from 2020–21 only (`10_rq1.py`); the earlier
[`TARGET_ANALYSIS.md`](../ER5_data/TARGET_ANALYSIS.md) looked at 2022 once for the same question.*

A target is useful for comparing models if simple forecasts leave room above them, and useful
for *this* project if other counties carry information the county does not already have.
Temperature fails both tests; precipitation passes both.

**Temperature is nearly solved by persistence at short range.** Carrying the last value forward
explains 97.5 % of the variance one hour ahead and 83.5 % three hours ahead (94.3 % and 74.9 %
after the seasonal and daily cycles are removed). For precipitation the same forecast explains
25 % at one hour and is worse than the mean from three hours on. Hour-to-hour autocorrelation
says the same: 0.98 / 0.81 / 0.62 at lags of 1 / 6 / 24 h for temperature anomalies, against
0.76 / 0.25 / 0.05 for hourly rain.

**Temperature barely varies across Georgia — even as an anomaly.** Raw temperature is
correlated 0.93 between grid cells 300–500 km apart, largely because every county shares the
calendar and the clock. Removing the seasonal and daily cycles lowers this only to 0.77, and to
0.94 at 100–150 km. Six-hour rain totals fall from 0.93 at 20–50 km to 0.62 at 100–150 km and
0.18 at 300–500 km. (Correlations use one series per grid cell, so the seven duplicated county
pairs do not inflate the shortest bin.)

**Neighbours add nothing to temperature and a lot to rain.** A ridge regression for the
temperature anomaly six hours ahead scores R² 0.634 from a county's own history and 0.638 with
its five nearest cells added (+0.004). For the six-hour rain total the same pair is 0.174 and
0.212 (+0.039), and the neighbours *alone* (0.211) beat the county's own history.

**Rain is also the harder statistical object.** 53 % of county-hours have exactly zero rain, and
the zero fraction has a strong daily cycle in summer only (17 % at 16 UTC, about midday local
time, to 71 % at 06 UTC), so the target is zero-inflated, skewed and non-stationary within the day.

**Wind.** Over all hours the statewide 10 m wind has no preferred direction (directional
constancy 0.08). When it is raining it comes from the south (mean 182°, constancy 0.39; 197° in
winter). That is relevant to N1: direction is informative when it rains, but the wind that
carries rain is a southerly inflow near the surface, not necessarily the motion of the rain.

Precipitation therefore leaves headroom above simple forecasts and has spatial structure at
exactly the scale of the state, which is why the project forecasts it.

![temperature vs rain](figures/rq1_temperature_vs_rain.png)
![wind rose](figures/rq1_wind_rose.png)
![zero fraction](figures/rq1_zero_fraction.png)

---

## Combined table (all roles)

[`results/COMBINED_test_common.md`](results/COMBINED_test_common.md), built by
`11_combined_table.py`: every prediction file in `results/preds/` through the shared scorer,
by horizon, plus each family's with-space vs control contrast at 6 h with Holm. **Today it holds
only Role A's families** — no other role's `test_common` files are on `main` yet (Role C's are on
the `wca-transformer` branch). Re-run the script as files land; add a family's
(with-space, control) pair to `SPACE_VS_CONTROL` at the top of the script. Role C's branch also
carries `baseline_persistence` / `baseline_climatology` files for 6 h under the same names as
ours; they come from the same shared functions, so either copy can be kept on merge.

---

## Limits and things to know

- **"Global" means statewide.** The data stop at Georgia's border (about 500 km across), so the
  global summary cannot see weather before it enters the state — the western counties gain
  least. A larger domain would probably raise the global gain at 12–24 h.
- **One test year.** Season contrasts rest on 13 weeks each; the 24-h global gain is driven by
  winter and spring.
- **Shared limitations** (`SHARED_PACKAGE.md`): we forecast ERA5's precipitation, a model
  product; inputs at t contain some information from observations up to ~12 h later.
- **Boosted model.** scikit-learn's histogram gradient boosting, because LightGBM needs an
  OpenMP library this laptop does not have. Same algorithm family; scores match Role B's
  LightGBM to within 0.0006 Brier. The configuration is deliberately not tuned.
- **Early stopping** used the validation weeks, so validation scores of the boosted models are
  slightly optimistic; the test scores are not affected.
- **Found during validation, fixed before the freeze:** the first logistic solver could
  diverge on regime experts with almost no rain, which made the mixture look worse than its
  control at 1 h; step halving fixed it and all linear models were refitted. An indexing error
  in the grid-cell lookup was caught before any model used it.
- **Not done** (explore menu): HMM over regimes (the transition matrix in
  `results/regime_transitions.csv` is a first look), MinT reconciliation, DMD, zero-shot time
  series foundation models.

## Compute

Apple M2 Pro laptop (12 cores, 16 GB), CPU only. Boosted models: 66 model pairs (classifier +
regressor), about 3 h in total; 70–190 trees of up to 63 leaves each, 47 (own) to 163 (both)
input columns. Linear models: 47–163 coefficients per target, seconds to fit; the mixture has
12 × 48 × 2. Low-rank: 10 978 parameters, seconds. Scoring with the shared bootstrap: about
10 minutes per split with six processes.

## Reproduce

```bash
pip install -r Vivian_Role-A/requirements.txt               # pinned; geopandas only for the maps
python Vivian_Role-A/01_baselines.py        # baselines, Lagrangian α (validation)
python Vivian_Role-A/02_regions.py          # regions, maps, artefacts/regions_learned*.json
python Vivian_Role-A/03_regimes.py          # regime selection, catalogue, artefacts/regimes.npz
python Vivian_Role-A/04_linear.py           # linear N4 contrast, regime models (validation)
python Vivian_Role-A/05_lowrank.py          # low-rank selection and validation
python Vivian_Role-A/06_n4_boosted.py       # boosted N4 contrast: trains and saves the models
python Vivian_Role-A/09_analysis.py val     # validation tables and figures
python Vivian_Role-A/07_freeze.py           # freeze; then the single test run:
python Vivian_Role-A/08_test.py && python Vivian_Role-A/09_analysis.py test_common
python Vivian_Role-A/10_rq1.py              # RQ1 evidence (2020–21 only)
python Vivian_Role-A/11_combined_table.py   # cross-family table over results/preds/
```

`common.py` holds the statewide summaries, feature sets, solvers, the freeze and the
pre-registered contrasts; `models.py` the baselines, linear models, mixture and low-rank model;
`plots.py` the figure style and county maps.
