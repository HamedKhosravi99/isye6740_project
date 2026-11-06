# Suggested project plan

*A suggestion for discussion, structured on CRISP-DM. Roles are Person A–E — pick whichever fits
you.*

**Question.** At 0.25° county resolution, does information from other counties improve 1–24 h
precipitation forecasts — through which mechanism — and can it let us forecast a county we have
almost no data for?

---

## Novelty — what goes beyond applying existing methods

Three contributions, from most to least methodological. Each lists its closest prior work so we
claim only the difference. **Before the write-up, each owner should read the closest papers
listed and confirm the claim still holds.**

### N1 — Wind-conditioned attention bias (WCA) · *method* · owner: Person C

Existing spatial models use either a **fixed physical graph** (distance- or wind-weighted edges)
or a **learned, opaque graph** (adaptive adjacency, unconstrained attention). Fixed distance
graphs cannot express that weather moves downwind; opaque learned graphs cannot be checked
against physics. WCA sits between them.

For every county pair (i, j) at time t, express the displacement from i to j in the frame of i's
current wind: **along-wind distance, cross-wind distance, and total distance**. A tiny MLP maps
those three numbers to an attention bias per head, added to the attention logits before softmax.
It is recomputed every timestep, because the wind changes.

- It **contains the existing ideas as special cases**: if the MLP ignores along/cross-wind it
  becomes an isotropic distance bias; if it is frozen to a fixed upwind kernel it becomes a
  wind-weighted graph. So the ablations directly answer *which part matters*.
- It is **interpretable by construction**: plotting the learned MLP shows what it has learned
  about upwind vs downwind vs crosswind.
- Closest prior work: relative-position bias (Swin, Graphormer); wind-weighted graphs
  (PM2.5-GNN; the wind-improved precipitation GCN, Frontiers 2022); physics-guided decoupling
  (arXiv 2511.20257) — **read this one closely before claiming N1.**

### N2 — Cold-start forecasting at a county with almost no history · *application* · owner: Person B

A new county — or a new weather station — arrives with only K hours of data
(K = 24, 72, 168). Can we forecast it? Compared approaches:

- **tabular foundation models** (TabPFN-TS-style, TabICL) used in-context, with the
  **neighbouring counties' features as additional context** — no training on the new county;
- LightGBM trained on other counties;
- the spatial models (C, D, E) trained on other counties.

The earlier phase of this repository (`geotab/`) found that tabular foundation models beat
gradient boosting decisively when target labels are scarce (K = 8: 0.833 vs 0.688 AUROC) and
lose when source data is abundant. N2 tests whether that holds for spatio-temporal
precipitation, where neighbours carry real signal.

Closest prior work (checked): TabPFN-TS (arXiv 2501.02945) uses only a series' own history
as context; cold-start photovoltaic forecasting (arXiv 2606.07457) uses a physics-simulated
history as context, with no model trained on other sites. Spatial information at prediction
time exists elsewhere — Gaussian-process precipitation forecasts at withheld stations (arXiv
2602.03609), retrieval of correlated locations for temperature at new sites (arXiv
2510.16695), cross-series attention in Chronos-2 (arXiv 2510.15821). Not found: hourly
precipitation at a held-out location with a tabular foundation model given the target's few
labelled hours plus neighbouring locations' rows, compared against global gradient boosting
with and without adaptation on the same hours. (Result: see `Hamed_Role-B/README.md`.)

### N3 — A controlled answer to "does space help?" · *empirical design*

Every model family is run **with and without spatial information**, under one protocol, with
statistics that respect spatial dependence (159 correlated counties ≈ 20–40 effective samples).
This answers, per architecture and per horizon, how much space actually buys — a question most
spatio-temporal papers answer only against weaker baselines.

### N4 — Is useful spatial information local or global, and does it change with season? · *empirical* · owner: Person A

Every spatial model in this plan assumes the useful information is **local**: nearby counties,
graph neighbours, a convolution kernel. An alternative is that it is **global**: the statewide
weather situation (a "regime") sets the odds of rain everywhere at once. N4 compares the two
under the same no-space control, by season and horizon.

Initial checks on our data (`src/structure_diagnostics.py`) say both are plausible and that the
balance should shift with season:

- **Spatial structure changes with season.** Correlation at 100–150 km is 0.44 in summer against
  ~0.65 in other seasons; the leading EOF explains 32% in summer against 53–57%; nine-region
  maps drawn from each season agree only moderately (ARI 0.34–0.55). Summer rain is convective
  and local; frontal rain in other seasons is organised at large scale.
- **Weather regimes carry information.** Eight regimes learned (GMM) from the *non-precipitation*
  variables, training years only, give a chance of > 1 mm in the next 6 h ranging from 0.000 to
  0.427 (base rate 0.138). Adding the regime probabilities to a county's own history raises
  AUROC from 0.872 to 0.889.

Hypothesis to test, not assume: global information matters more in summer, local information
more in frontal seasons.

Closest prior work: regime-conditioned forecasting and mixture-of-experts gated by regime
(arXiv 2509.11459; RMM-VAE, NeurIPS 2023 workshop); seasonal precipitation regionalization (HESS
2008). We use both as methods. What is not found is the local-vs-global comparison under one
controlled design.

### Not claimed as novel

- **Wind-weighted GCNs** — exist; we use them as a baseline.
- **"Does attention rediscover advection?"** — already studied (arXiv 2405.06590; arXiv
  2511.20257 reports attention shifting westward with lead time). We still run the check on our
  models, as a diagnostic, and cite it.
- **Spatial hold-out** — standard spatial cross-validation (Roberts et al. 2017).
- **Regime-conditioned forecasting / mixture of experts by regime** — exists; used as a method in N4.
- **Data-driven and seasonal regionalization** — established climatology; used as a method in N4.

---

## Professor's guidance and where it lands

From a conversation with the instructor, who said the current scope is strong enough for a class
project:

| guidance | where it is in the plan |
|---|---|
| "Graph spatial — RNN and GNN together, start with that" | Person D's starting model is a GCN with an LSTM/GRU temporal encoder |
| GNNs suffer from oversmoothing; use a properly sized model | Person D: 1–2 graph layers with residual connections |
| GAT was popular, less so now | Person D: GAT stays optional |
| Distance between specific counties | distance matrix and distance-weighted adjacency (Phase 3); Person D |
| Divide the map into regions, treat regions as nodes, connect adjacent regions; look at how Google DeepMind predicts weather | NOAA's nine climate divisions, region adjacency and county contiguity are ready in Phase 3; Person A learns data-driven regions; Person D's optional region-node graph follows GraphCast's coarse mesh; GraphCast, GenCast and DGMR (DeepMind's precipitation nowcasting) in related work |
| Boosting and random forest — how they fit the data | Person B: random forest added; learning curves and feature importance |
| Not only GNNs; uses beyond prediction | Person A's region and regime maps; Person B's feature importance; Person E's Bayesian hierarchical model |

---

## How the work is organised

**One blocking step — now done ([`SHARED_PACKAGE.md`](SHARED_PACKAGE.md)) — then everything runs
in parallel.**

```
        Phase 3 shared package — done (SHARED_PACKAGE.md)
                                 │
   ┌──────────────┬──────────────┼──────────────┬──────────────┐
   ▼              ▼              ▼              ▼              ▼
Regions,       Trees, RF,    Transformers    GNN + LSTM     Grid &
regimes,       tabular FMs   + WCA (N1)                     sequence,
local vs       + N2 (B)      (C)              (D)           Bayesian
global, N4 (A)                                              hierarchical (E)
   │              │              │              │              │
   └──────────────┴──────────────┴──────────────┴──────────────┘
                                 │
             shared prediction files → one comparison table
```

**Every model family carries its own no-space control.** Each person's main result — *my
architecture with spatial information vs. the same architecture without it* — is self-contained
and needs nothing from anyone else. There is no separate evaluation role: everyone evaluates their
own models with the shared scorer under the universal settings in Phase 5.

---

## Phase 1 — Business Understanding

- [ ] Agree the research questions:
  - **RQ1** Why precipitation rather than temperature?
  - **RQ2** Within each architecture, does spatial information help — and at which horizons?
  - **RQ3** Which mechanism carries it: fixed isotropic (GCN-iso, convolutions), fixed directional
    (upwind features, GCN-wind), learned (attention, adaptive graphs), learned in the wind's
    frame (WCA, **N1**), or global (statewide weather regime, leading EOFs — **N4**)?
  - **RQ4** Can we forecast a county we never trained on — zero-shot (spatial hold-out) and with
    only K hours of history (cold start, **N2**)?
  - **RQ5** Is the useful spatial information local or global, and does that change with
    season (**N4**)?
- [ ] Agree up front that a clean negative counts: "space does not help this architecture at this
  horizon" is a result, because the control is clean.
- [ ] Scope: we predict ERA5's precipitation field. ERA5 precipitation is forecast-model output
  consistent with ERA5 wind, so gains from wind features may overstate transfer to observed
  rainfall. ERA5 analyses at hour t come from a 12-hour 4D-Var window, so inputs carry some
  information from observations up to ~12 h later — skill is somewhat optimistic relative to
  real time. No causal claims.

## Phase 2 — Data Understanding

Done: `ER5_data/DATA_CHECK.md`, `ER5_data/TARGET_ANALYSIS.md`.

Additions — **non-blocking, anyone, any time** (good things to do while waiting for Phase 3):

- [ ] Temperature spatial correlation on **anomalies** (diurnal and seasonal cycle removed) — checks
  the RQ1 argument.
- [ ] Drop the 7 duplicate county pairs from the 0–25 km correlation bin.
- [ ] Precipitation autocorrelation at 1 / 3 / 6 / 12 / 24 h.
- [ ] Zero-fraction by season × hour (54% overall).
- [ ] Wind rose — does weather arrive from a consistent direction? (Directly relevant to N1.)

## Phase 3 — Data Preparation  ✅ done

Built in one go; 33 tests. **How to use it: [`SHARED_PACKAGE.md`](SHARED_PACKAGE.md).**
Code: `src/data.py`, `src/spatial.py`, `src/score.py`, `src/heads.py`, `src/baselines.py`;
artefacts in `data/spatial/`; tests in `tests/`.

### Drop 1 — loader, splits, targets, scorer

- [x] **Shared loader** — `load(split, horizon)` for sequence / graph / grid models, `tabular()`
  with named columns for trees.
- [x] **Temporal split:** train = 2020–21 minus validation and embargo; validation = 13 weeks,
  every 4th 7-day block of 2021; test = 2022. **Embargo 96 h** (72 h input + 24 h target): no hour
  of data is in both a training and a validation/test sample. *(3 days was not enough.)*
- [x] **Common evaluation origins** (`test_common`): 4 a day, **rotating through the hours** —
  a fixed 00/06/12/18 subset would put half the origins on ERA5's 06/18 UTC forecast seam.
- [x] **Targets:** per-hour increments for 1, 3, 6, 12, 24 h on the same origins; occurrence =
  total > **H/6 mm** (1 mm in 6 h; base rates 0.12–0.23 across horizons). Verified that
  precipitation at hour t is the rain in the hour *ending* at t, so it is a legal input.
- [x] **Own-history features:** 8 variables × 72 h, cyclic hour-of-day and day-of-year, static
  fields. Rain climatology is opt-in (it is label information for held-out counties).
- [x] **Conventions:** `lon − 360`; precipitation clipped at 0 and `log1p`; scalers fitted on
  train only (with `fold=k`, on that fold's training counties only).
- [x] **Scorer + prediction format:** completeness and truth checks (catches shifted labels),
  per-county-then-mean metrics, weekly block bootstrap shared across files, seeds, seasons,
  Holm.
- [x] **Hurdle head** — gate at the occurrence threshold.

### Drop 2 — spatial artefacts

- [x] **Nearest-5** distinct grid cells (twins never count as each other's neighbours).
- [x] **Upwind-5** per hour, from wind ≤ t; computed in seconds rather than stored. 17 % of rows
  fall back to nearest-5 (upstream point outside Georgia) and are flagged.
- [x] **Wind frame** for N1, computed per batch; **one shared upwind kernel**, row-normalised,
  for D's GCN-wind and C's fixed-kernel ablation.
- [x] **Graphs and grid:** distance matrix and Gaussian adjacency; county **contiguity** (Census
  2025) for CAR/BYM; **NOAA's nine climate divisions** with region adjacency (the fallback
  regions for D and E); 18 × 19 grid index and mask.
- [x] **Static features:** elevation from ERA5's own surface geopotential (same grid — no SRTM
  needed), orography std, land-sea mask, lake cover.
- [x] **Spatial folds:** 5 contiguous latitude bands of whole grid rows, 50 km buffer, twins
  together. Tuned on validation × training counties; held-out labels never used, their inputs
  available throughout.
- [x] **Cold-start protocol:** 12 monthly episodes in 2022 (and 13 on validation weeks for
  tuning); the K hours before each evaluation window are the history, so every K is scored on
  the same rows; the information set is written down in `SHARED_PACKAGE.md`.

**Changed from the original Phase 3 text:** embargo 96 h, not 3 days; rotating common origins;
elevation from ERA5, not SRTM; upwind computed, not stored; cold start = K labelled hours of
the new county with ordinary inputs, scored on fixed episodes (originally "the first K hours of
the test period"); spatial folds via `fold(k)` / `load(..., fold=k)` instead of
`load("fold0")`; no refit on train + validation; climatology opt-in.

## Phase 4 — Modelling  ✅ fully parallel

Each person owns one family: a **core** set (required) and an **explore** menu (optional — pick
what interests you). Every model, core or explore, follows the Phase 5 settings and is run with
its no-space control where that is meaningful.

### Person A — Regions, regimes, and local vs global + **N4**

Phase 3 is built, so A starts here. A's work is the project's
unsupervised-learning pillar — PCA/EOF, spectral clustering and Gaussian mixtures are core course
methods — and it produces results that are useful beyond prediction.

| | what | no-space control / role |
|---|---|---|
| core | **Regions**: spectral clustering on the county correlation graph, EOF/PCA, k-means / GMM; compare with NOAA's nine Georgia climate divisions (adjusted Rand index); repeat per season | deliverable: region maps |
| core | **Regimes**: GMM on the leading EOFs of the non-precipitation state at the forecast origin, fit on training years; describe each regime by its composite pressure, wind and water-vapour pattern and its rain probability | deliverable: regime catalogue |
| core | **Regime models**: own history + regime probabilities; regime-gated mixture of experts (one expert per regime) | own history only |
| core | **Low-rank model**: forecast the leading ~10 EOF score series (linear dynamical system / Kalman filter, or VAR), then reconstruct all 159 counties | own history only |
| core | **N4 contrast**: one fixed simple model, four inputs — own · own + local (nearest-5) · own + global (regime / EOF) · own + both — by season and horizon | own history only |
| core | quick baselines: persistence · 24 h persistence · month×hour climatology · Lagrangian persistence | the floor |
| explore | **HMM** over regimes — how persistent, and how predictable, is the regime itself? | — |
| explore | **Multi-scale reconciliation** (MinT): coherent county / region / state forecasts; learned vs NOAA vs seasonal hierarchy | — |
| explore | **DMD / Koopman** forecasting in EOF space | own history only |
| explore | Chronos-Bolt, TimesFM, Moirai zero-shot | univariate own history |

Two controls that keep N4 honest:

- **Regime vs raw variables.** The regime is a compressed summary of the other variables, which
  already help a lot. Compare own + regime against own + the county's own other variables, and
  against own + the raw statewide state. A regime that only matches the raw state is still
  useful (8 interpretable numbers instead of hundreds) but is not extra information.
- **No leakage.** Regimes and EOFs are fit on training years only and computed from variables at
  the forecast origin.

A's regions and regimes are offered to Persons D and E (region nodes, a hierarchy level) but are
never required — both can fall back on NOAA's climate divisions, so this adds no blocking.
A also writes the RQ1 section and, at the end, runs the shared scorer over all prediction files
for the combined table.

### Person B — Trees, random forest, tabular foundation models + **N2**

Phase 3 is built, so B starts here; pick freely from the explore menu.

| | model | no-space control |
|---|---|---|
| core | **LightGBM**: own + nearest-5 · own + upwind-5 | own-history features only |
| core | **Random forest**: own + nearest-5 · own + upwind-5 | own-history features only |
| core | **How the trees fit the data**: learning curves, train-vs-validation gap, and SHAP / permutation importance — which variables, lags and neighbours matter, and whether upwind or nearest matters more, by horizon and season | — |
| core | **N2 cold-start study** across K = 24, 72, 168 | — |
| core | **TabPFN-TS-style / TabICL** in-context, with neighbour features as context | own-history features only |
| explore | **XGBoost, CatBoost** | own-history features only |
| explore | **Quantile LightGBM / NGBoost** — probabilistic precipitation | own-history features only |

B's upwind-vs-nearest result is cheap and early — worth sharing as soon as it exists, since it
tells C, D and E whether wind direction is likely to matter. Information, not a gate.
(Use TabPFN 2.2.1 or TabICL — newer TabPFN releases need an account and API token.)

### Person C — Transformers + **N1 (WCA)**

| | model | no-space control |
|---|---|---|
| core | **T-spatial**: time-token encoder per county + one attention layer across the 159 counties | attention masked to self **and** own-history input only |
| core | **WCA (N1)** — the same model with the wind-frame attention bias | same control |
| core | **WCA ablations**: drop along/cross-wind inputs (→ isotropic distance bias) · fixed upwind kernel instead of learned MLP | — |
| core | **diagnostic**: plot the learned bias; check attention against the upwind direction (cite prior work) | — |
| explore | **PatchTST** (Nie et al. 2023) — patched, channel-independent | temporal-only by design |
| explore | **iTransformer** (Liu et al. 2024) — variables as tokens | temporal-only by design |
| explore | **factorised space-time transformer** — alternate time and space attention | masked space attention |

Masking attention alone is not a space ablation if neighbour features are still in the input —
the control must be masked attention **and** own-history input.

### Person D — Graph neural networks

Following the instructor's advice, the starting point is a GNN and an RNN together: an
LSTM/GRU encodes each county's history, and graph layers mix information across counties
(DCRNN / GConvLSTM style). Keep it to 1–2 graph layers with residual connections — deeper GCNs
oversmooth, making neighbouring counties' predictions indistinguishable.

| | model | no-space control |
|---|---|---|
| core | **GCN-iso + LSTM** — distance-weighted adjacency | identity adjacency |
| core | **GCN-wind + LSTM** — directed, wind-weighted adjacency (baseline for N1) | identity adjacency |
| explore | **Region-node graph** — counties pass messages through region nodes and adjacent regions (the coarse-mesh idea in DeepMind's GraphCast); regions from Person A or NOAA's climate divisions | identity adjacency |
| explore | **GAT, GraphSAGE** | identity adjacency |
| explore | **DCRNN** (Li et al. 2018) — diffusion convolution + RNN | identity adjacency |
| explore | **STGCN** (Yu et al. 2018) | identity adjacency |
| explore | **Graph WaveNet** (Wu et al. 2019) — learns an *adaptive* adjacency alongside the physical one | identity adjacency |
| explore | **MTGNN** (Wu et al. 2020) — learns the graph entirely | identity adjacency |

Graph WaveNet and MTGNN add a sharp sub-question to RQ3: **does a graph learned from data beat a
physical one (distance, wind)?** — and what does the learned graph look like on a map?
Dense 159 × 159 adjacency throughout: no graph library needed, and PyG scatter ops don't run on
Apple MPS.

### Person E — Grid and sequence models

| | model | no-space control |
|---|---|---|
| core | **ConvLSTM** on the 18×19 grid with 3×3 kernels | 1×1 kernels (no spatial receptive field) |
| core | **U-Net** on the grid | 1×1 kernels |
| core | **LSTM / TCN per county** — the pure temporal reference for all families | temporal-only by design |
| explore | **TrajGRU** (Shi et al. 2017) — location-variant connections, designed for precipitation nowcasting | 1×1 kernels |
| explore | **PredRNN** (Wang et al. 2017) | 1×1 kernels |
| core | **Bayesian hierarchical spatial model** — county effects within regions plus a spatial random effect (e.g. CAR / BYM); compares a traditional statistical model with the ML/DL families; regions from Person A or NOAA's climate divisions | no spatial random effect |
| explore | **conformal prediction** over everyone's prediction files — distribution-free intervals; does coverage hold per county and under shift? | post-hoc; blocks no one |

The 7 county pairs sharing a grid cell get identical predictions by construction; empty grid cells
must be masked out of the loss.

## Phase 5 — Universal evaluation settings

**Everyone follows these on their own models.** Following them is what makes the results
comparable without anyone coordinating.

| setting | rule |
|---|---|
| **Data** | the shared loader only — no private preprocessing |
| **Tuning** | training and validation data only |
| **Test set** | 2022, run **once**, after your model is final (it was touched once for target selection — say so in the report) |
| **Origins** | report on `test_common` (4 origins a day, rotating through the hours); full test set too if your model is cheap |
| **Horizons** | 6 h is primary and required; 1, 3, 12, 24 h for at least your best with-space variant and your control |
| **Required runs** | core models with their no-space control, at the same tuning budget |
| **Seeds** | 3 for your headline variant and control (`__s<seed>` in the file name; `compare` averages them); 1 is fine for explore models |
| **Metrics** | via the shared scorer. Headline: amount RMSE; occurrence AUROC, AUPRC, Brier. Diagnostic: ECE (pooled), bias. Descriptive only: MAE, and RMSE without the top 1 % of observed totals (it conditions on the outcome). The big 2022 events are the 16 Jan storm and Tropical Storm Nicole (11 Nov); Ian's remnants were minor here |
| **Aggregation** | per county, then averaged — never pooled over rows; report the worst county too |
| **Uncertainty** | the scorer's block bootstrap over weeks, resampled jointly across all counties |
| **RQ4** | spatial models run once on the five shared spatial folds, tuned on validation × training counties; held-out labels never used, inputs available throughout. N2 uses the shared cold-start protocol and its information set, tuned on the validation episodes |
| **Compute** | report parameter count, training time, hardware |
| **Output** | one prediction file per model × horizon × split, in the shared format |
| **Write-up** | your section of the report: what you built, with-space vs control, horizon curve, RQ4 result |

Your main claim is **with-space vs your own control** — it needs no one else's results. At the
end, Person A runs the scorer over all prediction files for the cross-family table, with Holm
correction over the pre-registered contrasts.

## Phase 6 — Reproducibility

- [ ] Everyone imports the shared loader and scorer.
- [ ] Prediction files committed under `results/preds/` (Git LFS; each test file with its val file).
- [ ] `what_<yourname>_did.md` per person (see README housekeeping).
- [ ] The final report is assembled from each person's section plus the combined table.

---

## Shared interfaces — as built (details in [`SHARED_PACKAGE.md`](SHARED_PACKAGE.md))

```python
load(split, horizon, stride=1, standardize=True, climatology=False, fold=None) -> dict
#   split in {"train", "val", "test", "test_common", "cold24", "cold72", "cold168"}
#   x_seq [n, 159, 72, 8] (lazy) · x_time [n, 4] · x_static [159, S]
#   y_amount [n, 159, H] increments · y_total [n, 159] · y_occ [n, 159]
#   nbr_idx [159, 5] · upwind_idx [n, 159, 5] · wind_frame(i) · wind_adjacency(i)
#   adjacency_distance [159, 159] · origin_idx, origin_time, county_id
tabular(split, horizon, nbr=None | "nearest" | "upwind") -> {"X", "y_total", "y_occ", "keys"}
fold(k) -> {"test", "buffer", "train"}        cold_start(K, horizon, split="test" | "val")
```

```
data/spatial/  static.parquet · nbr_idx.npy · adjacency_distance.npy · adjacency_contiguity.npy
               grid_index.npy · grid_mask.npy · regions_noaa.json · folds.json · cold_start.json
results/preds/<family>_<variant>__H<h>__<split>[__s<seed>].parquet
               origin_time, county_id, p_occ, mu_total, y_total, y_occ
```

```python
score(path_or_seed_list, season=None)        # per-county → mean, block-bootstrap CI, worst county
compare(a, b)                                # paired a − b, p-value; holm(pvalues); score_all()
```

---

## Dependencies

**Phase 3 is done, so nothing blocks anyone.** Everyone can start their core models now.

A's regions and regimes are optional inputs for D and E, never blocking: NOAA's nine climate
divisions are already in `data/spatial/` as the fallback.

---

## Risks

| risk | what it means | mitigation |
|---|---|---|
| Regime gain is just the other variables, compressed | N4's "global" effect is not extra information | the regime-vs-raw-variables control in Person A's section |
| N1 shows no gain over isotropic bias | "wind direction adds nothing at this resolution" | the ablations make that a clean result; the learned-bias plot is still informative |
| N1 turns out to exist already | the claim shrinks to N2 + N3 | read arXiv 2511.20257 and the wind-GCN paper *before* the write-up, not after |
| Upwind ≈ nearest | likely: 10 m wind isn't steering flow, and at 2–4 m/s a 3 h displacement is under one 28 km cell | B's early comparison tells everyone; longer horizons are where direction should matter |
| Foundation models too slow on a laptop | can't score the full test set | the common evaluation origins (`test_common`, 4 a day) |
| Space doesn't help one architecture | "space doesn't help this architecture at this horizon" | a result — the built-in control makes it clean |
| Someone preprocesses privately | results stop being comparable | universal settings: shared loader only |
| Cross-family comparison is uneven | ranking across families is soft | primary claims are within-family; report tuning budget and parameter count |

---

## References

**Found while checking novelty**
- Wind-improved spatiotemporal convolutional network for precipitation (GCN with wind direction) —
  [Frontiers in Environmental Science, 2022](https://frontiersin.org/journals/environmental-science/articles/10.3389/fenvs.2022.1039764/full)
- Interpretable air pollution forecasting by physics-guided spatiotemporal decoupling —
  [arXiv 2511.20257](https://arxiv.org/html/2511.20257v1)
- Decomposing weather forecasting into advection and convection with neural networks —
  [arXiv 2405.06590](https://arxiv.org/html/2405.06590v1)
- Multistream graph attention networks for wind speed forecasting —
  [arXiv 2108.07063](https://arxiv.org/pdf/2108.07063v3)
- The tabular foundation model TabPFN outperforms specialized time series forecasting models
  (TabPFN-TS) — [arXiv 2501.02945](https://arxiv.org/html/2501.02945v2)
- Time series foundation models for cold-start photovoltaic forecasting —
  [arXiv 2606.07457](https://arxiv.org/pdf/2606.07457)

**Added for the instructor's guidance and N4**
- Lam et al., GraphCast: learning skillful medium-range global weather forecasting, *Science* 2023
- Price et al., GenCast: probabilistic weather forecasting with machine learning, *Nature* 2025
- Ravuri et al., Skilful precipitation nowcasting using deep generative models of radar (DGMR),
  *Nature* 2021 — DeepMind's short-range precipitation model, the closer reference for 1–24 h
- Lerch et al., Forecaster's dilemma: extreme events and forecast evaluation, *Statistical
  Science* 2017 — why scores restricted to observed extremes are not proper
- Knowledge-guided adaptive mixture of experts for precipitation prediction —
  [arXiv 2509.11459](https://papers.cool/arxiv/2509.11459)
- Machine learning for weather regimes (RMM-VAE) —
  [NeurIPS 2023 workshop](https://discovery.ucl.ac.uk/10186653/1/NeurIPS2023_MLforWeatherRegimes_YKovalchuk.pdf)
- Seasonal precipitation regionalization —
  [HESS 12, 1309, 2008](https://hess.copernicus.org/articles/12/1309/2008/)
- Michelangeli, Vautard & Legras 1995 (weather regimes by clustering) · von Luxburg 2007
  (spectral clustering) · Wickramasuriya, Athanasopoulos & Hyndman 2019 (MinT reconciliation) ·
  Besag, York & Mollié 1991 (BYM) · NOAA NCEI climate divisions

**Model families** (cite from the original papers)
Zeng et al. 2023 (DLinear) · Nie et al. 2023 (PatchTST) · Liu et al. 2024 (iTransformer) ·
Ansari et al. 2024 (Chronos) · Das et al. 2024 (TimesFM) · Woo et al. 2024 (Moirai) ·
Li et al. 2018 (DCRNN) · Yu et al. 2018 (STGCN) · Wu et al. 2019 (Graph WaveNet) ·
Wu et al. 2020 (MTGNN) · Wang et al. 2020 (PM2.5-GNN) · Ying et al. 2021 (Graphormer) ·
Liu et al. 2021 (Swin, relative-position bias) · Shi et al. 2015 (ConvLSTM) ·
Shi et al. 2017 (TrajGRU) · Wang et al. 2017 (PredRNN) · Pulkkinen et al. 2019 (pySTEPS) ·
Roberts et al. 2017 (spatial cross-validation)
