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

Closest prior work: TabPFN-TS (TabPFN for time series, arXiv 2501.02945); cold-start
photovoltaic forecasting with time-series foundation models (arXiv 2606.07457). Not found:
precipitation at new locations with spatial context in-context.

### N3 — A controlled answer to "does space help?" · *empirical design*

Every model family is run **with and without spatial information**, under one protocol, with
statistics that respect spatial dependence (159 correlated counties ≈ 20–40 effective samples).
This answers, per architecture and per horizon, how much space actually buys — a question most
spatio-temporal papers answer only against weaker baselines.

### Not claimed as novel

- **Wind-weighted GCNs** — exist; we use them as a baseline.
- **"Does attention rediscover advection?"** — already studied (arXiv 2405.06590; arXiv
  2511.20257 reports attention shifting westward with lead time). We still run the check on our
  models, as a diagnostic, and cite it.
- **Spatial hold-out** — standard spatial cross-validation (Roberts et al. 2017).

---

## How the work is organised

**One blocking step, then everything runs in parallel.**

```
        Phase 3 shared package — Person A (Drop 1) + Person B (Drop 2), in parallel
                                 │
   ┌──────────────┬──────────────┼──────────────┬──────────────┐
   ▼              ▼              ▼              ▼              ▼
Baselines +    Trees +       Transformers     Graphs        Grid &
TS foundation  tabular FMs   + WCA (N1)                     sequence
models (A)     + N2 (B)      (C)              (D)           (E)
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
    (upwind features, GCN-wind), learned (attention, adaptive graphs), or learned in the wind's
    frame (WCA, **N1**)?
  - **RQ4** Can we forecast a county we never trained on — zero-shot (spatial hold-out) and with
    only K hours of history (cold start, **N2**)?
- [ ] Agree up front that a clean negative counts: "space does not help this architecture at this
  horizon" is a result, because the control is clean.
- [ ] Scope: we predict ERA5's precipitation field. ERA5 precipitation is forecast-model output
  consistent with ERA5 wind, so gains from wind features may overstate transfer to observed
  rainfall. No causal claims.

## Phase 2 — Data Understanding

Done: `ER5_data/DATA_CHECK.md`, `ER5_data/TARGET_ANALYSIS.md`.

Additions — **non-blocking, anyone, any time** (good things to do while waiting for Phase 3):

- [ ] Temperature spatial correlation on **anomalies** (diurnal and seasonal cycle removed) — checks
  the RQ1 argument.
- [ ] Drop the 7 duplicate county pairs from the 0–25 km correlation bin.
- [ ] Precipitation autocorrelation at 1 / 3 / 6 / 12 / 24 h.
- [ ] Zero-fraction by season × hour (54% overall).
- [ ] Wind rose — does weather arrive from a consistent direction? (Directly relevant to N1.)

## Phase 3 — Data Preparation  ⛔ the only blocking step

**Owners: Person A builds Drop 1, Person B builds Drop 2 — at the same time, from day one.**

Splitting it matters because this is the only step anyone waits on. The two drops are
independent: Drop 2 needs only the county coordinates and the wind fields from the raw `.nc`
file, not A's loader. B writes its outputs to agreed file paths (see *Shared interfaces*), and
A's loader exposes them — A can stub those paths until B's files land.

B takes Drop 2 because B is its first and heaviest user: the upwind indices feed B's
upwind-vs-nearest test, and the cold-start protocol defines B's N2 study.

### Drop 1 — Person A — unblocks everyone's model development

- [ ] **Shared loader** — one function every model imports (interface below).
- [ ] **Temporal split:** 2020 + 2021 for development; validation = blocked weeks sampled across
  all of 2021; 2022 = test. 3-day embargo at each boundary.
- [ ] **Common evaluation origins:** a fixed subset of test origins (every 6th hour) that **every
  model reports on**, so expensive models (foundation models, large transformers) are comparable
  with cheap ones.
- [ ] **Targets:** per-hour increments for horizons 1, 3, 6, 12, 24 h (cumulative-summed so totals
  stay monotone in the horizon); occurrence labels with a threshold that scales with horizon.
- [ ] **Own-history features:** 8 variables × 72 h, cyclic hour-of-day and day-of-year, lat, lon.
- [ ] **Conventions:** `lon − 360`; clip precipitation at 0; `log1p` on precipitation inputs;
  scalers fit on training data only.
- [ ] **Shared scorer + prediction file format**, including the block bootstrap.
- [ ] **Hurdle-head reference** — ~20 lines, optional, so nobody reinvents it.

### Drop 2 — Person B — needed only for the with-space variants, N1 and N2

- [ ] **Nearest-5** county indices by haversine distance.
- [ ] **Upwind-5** county indices per timestep (average u, v over the lag window; displacement
  τ · 3600 · (u, v) m, ÷ 111 320 for latitude, ÷ (111 320 · cos φ) for longitude, sign −τ; wind
  only from ≤ t; points displaced outside Georgia fall back to nearest-5 and are flagged).
- [ ] **Wind-frame geometry for N1:** for every county pair and timestep, along-wind and
  cross-wind displacement (or the function to compute it on the fly — the full tensor is
  26 304 × 159 × 159 × 2).
- [ ] **Graph and grid artefacts:** distance matrix, distance-weighted adjacency, 18×19 grid mask
  (152 of 342 cells occupied).
- [ ] **Static features:** elevation (SRTM lookup — not in ERA5) and rainfall climatology.
- [ ] **Spatial folds** for RQ4: five contiguous north-to-south bands with a 50 km buffer excluded
  from training; the 7 duplicate county pairs kept in the same fold.
- [ ] **Cold-start protocol** for N2: for each held-out county, the first K hours of its test period
  are available as history (K = 24, 72, 168); the rest is evaluated.

## Phase 4 — Modelling  ✅ fully parallel

Each person owns one family: a **core** set (required) and an **explore** menu (optional — pick
what interests you). Every model, core or explore, follows the Phase 5 settings and is run with
its no-space control where that is meaningful.

### Person A — Baselines + time-series foundation models

| | model | no-space control / role |
|---|---|---|
| core | persistence · 24 h persistence · month×hour climatology | the floor |
| core | ridge / logistic on own history | linear floor |
| core | **Lagrangian persistence** — advect the current field along the wind (pySTEPS-style) | physics baseline with space |
| explore | **DLinear** (Zeng et al. 2023) | strong linear time-series baseline |
| explore | **VAR** across counties | classical spatio-temporal statistics |
| explore | **Chronos-Bolt, TimesFM, Moirai** zero-shot | univariate own history = control; + neighbour covariates where the model supports them |

A's modelling load is lighter on purpose: Phase 3 is front-loaded, and the foundation models need
no training. A also writes the RQ1 section and, at the end, runs the scorer over everyone's files
for the combined table — five minutes, blocks no one.

### Person B — Trees + tabular foundation models + **N2**

B also builds Phase 3 Drop 2, so B's explore menu is deliberately light — pick at most one.

| | model | no-space control |
|---|---|---|
| core | **LightGBM**: own + nearest-5 · own + upwind-5 | own-history features only |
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

| | model | no-space control |
|---|---|---|
| core | **GCN-iso** — distance-weighted adjacency | identity adjacency |
| core | **GCN-wind** — directed, wind-weighted adjacency (baseline for N1) | identity adjacency |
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
| **Origins** | report on the common evaluation origins (every 6th hour); full test set too if your model is cheap |
| **Horizons** | 6 h is primary and required; 1, 3, 12, 24 h for at least your best with-space variant and your control |
| **Required runs** | core models with their no-space control, at the same tuning budget |
| **Seeds** | 3 for your headline variant and control; 1 is fine for explore models |
| **Metrics** | via the shared scorer: amount RMSE (with and without the top 1% of events — Hurricane Ian's remnants in Sept 2022 will otherwise dominate), MAE flagged; occurrence AUROC, AUPRC, Brier, ECE |
| **Aggregation** | per county, then averaged — never pooled over rows; report the worst county too |
| **Uncertainty** | the scorer's block bootstrap over weeks, resampled jointly across all counties |
| **RQ4** | spatial models run once on the five shared spatial folds; N2 uses the shared cold-start protocol |
| **Compute** | report parameter count, training time, hardware |
| **Output** | one prediction file per model × horizon × split, in the shared format |
| **Write-up** | your section of the report: what you built, with-space vs control, horizon curve, RQ4 result |

Your main claim is **with-space vs your own control** — it needs no one else's results. At the
end, Person A runs the scorer over all prediction files for the cross-family table, with Holm
correction over the pre-registered contrasts.

## Phase 6 — Reproducibility

- [ ] Everyone imports the shared loader and scorer.
- [ ] Prediction files committed under `results/preds/`.
- [ ] `what_<yourname>_did.md` per person (see README housekeeping).
- [ ] The final report is assembled from each person's section plus the combined table.

---

## Shared interfaces — part of Phase 3, Drop 1

**Loader**

```python
load(split: str, horizon: int) -> dict
#   split    in {"train", "val", "test", "test_common", "fold0", ..., "fold4"}
#   returns  x_seq      [T, 159, 72, F]   own history
#            x_static   [159, S]          lat, lon, elevation, climatology
#            nbr_idx    [159, 5]          nearest-5             (Drop 2)
#            upwind_idx [T, 159, 5]       upwind-5 per step     (Drop 2)
#            wind_frame callable(t) -> [159, 159, 2]  along/cross-wind  (Drop 2, N1)
#            y_amount   [T, 159, H]       per-hour increments, mm
#            y_occ      [T, 159]          occurrence label
#            origin_time, county_id
```

**Drop 2 artefacts** — written by B, read by A's loader. Agree these paths on day one:

```
data/spatial/nbr_idx.npy            [159, 5]           nearest-5
data/spatial/upwind_idx.npy         [T, 159, 5]        upwind-5 per timestep
data/spatial/adjacency_distance.npy [159, 159]         distance-weighted
data/spatial/grid_mask.npy          [18, 19]           occupied grid cells
data/spatial/static.parquet         159 rows           elevation, rainfall climatology
data/spatial/folds.json             county -> fold     buffered spatial folds
data/spatial/cold_start.json        K -> history cut-off per held-out county
src/spatial.py                      wind_frame(t) -> [159, 159, 2]
```

**Prediction file** — one per model × horizon × split:

```
results/preds/<family>_<variant>__H<horizon>__<split>.parquet
columns: origin_time, county_id, p_occ, mu_amount, y_amount, y_occ
```

**Scorer**

```python
score("results/preds/gcn_iso__H6__test_common.parquet")  # per-county metrics + bootstrap CIs
compare(file_a, file_b)                                   # paired difference, block bootstrap
```

---

## Dependencies

| | blocks | who waits | how long |
|---|---|---|---|
| **Phase 3, Drop 1** (A) | everyone's model training | C, D, E (B is busy on Drop 2) | until Drop 1 ships |
| **Phase 3, Drop 2** (B) | only the with-space variants, N1 and N2 | C, D, E | built in parallel with Drop 1, so usually little or no extra wait; controls can be built meanwhile |

Drop 1 and Drop 2 do **not** depend on each other — they meet only at the agreed file paths.

That's all. After Drop 1, no person waits on another.

**While waiting for Drop 1:**

| person | can do meanwhile |
|---|---|
| **A** | building Drop 1 |
| **B** | building Drop 2 — nearest/upwind indices first, since C, D and E want them soonest |
| **C** | build the transformer on raw `.nc` windows; prototype the WCA bias MLP on random wind fields |
| **D** | write the GCN layer against random tensors of the right shape |
| **E** | build the grid mask and ConvLSTM on raw `.nc` fields |
| **anyone** | Phase 2 additions; reading the closest prior work for N1 and N2; the report skeleton |

---

## Risks

| risk | what it means | mitigation |
|---|---|---|
| Phase 3 slips | it is the only blocker | split across A and B in parallel; ship Drop 1 early and small; others prototype on raw `.nc` meanwhile |
| N1 shows no gain over isotropic bias | "wind direction adds nothing at this resolution" | the ablations make that a clean result; the learned-bias plot is still informative |
| N1 turns out to exist already | the claim shrinks to N2 + N3 | read arXiv 2511.20257 and the wind-GCN paper *before* the write-up, not after |
| Upwind ≈ nearest | likely: 10 m wind isn't steering flow, and at 2–4 m/s a 3 h displacement is under one 28 km cell | B's early comparison tells everyone; longer horizons are where direction should matter |
| Foundation models too slow on a laptop | can't score the full test set | the common evaluation origins (every 6th hour) |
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

**Model families** (cite from the original papers)
Zeng et al. 2023 (DLinear) · Nie et al. 2023 (PatchTST) · Liu et al. 2024 (iTransformer) ·
Ansari et al. 2024 (Chronos) · Das et al. 2024 (TimesFM) · Woo et al. 2024 (Moirai) ·
Li et al. 2018 (DCRNN) · Yu et al. 2018 (STGCN) · Wu et al. 2019 (Graph WaveNet) ·
Wu et al. 2020 (MTGNN) · Wang et al. 2020 (PM2.5-GNN) · Ying et al. 2021 (Graphormer) ·
Liu et al. 2021 (Swin, relative-position bias) · Shi et al. 2015 (ConvLSTM) ·
Shi et al. 2017 (TrajGRU) · Wang et al. 2017 (PredRNN) · Pulkkinen et al. 2019 (pySTEPS) ·
Roberts et al. 2017 (spatial cross-validation)
