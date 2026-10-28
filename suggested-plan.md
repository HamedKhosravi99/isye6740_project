# Suggested project plan

*A suggestion for discussion, structured on CRISP-DM. Roles are Person A–E — pick whichever fits
you.*

**Question.** At 0.25° county resolution, does information from other counties improve 1–24 h
precipitation forecasts — and if so, through which mechanism?

**What we would claim.** Not a new architecture. Spatial forecasting models, wind-directed
neighbourhoods and spatial hold-out all exist, and we cite them. What is ours is the **controlled
design**: four different architectures, each tested *with and without* spatial information under
one shared protocol. If space helps, we can say which mechanism carries it; if it doesn't, the
built-in controls make that a finding rather than a failure.

---

## How the work is organised

**One blocking step, then everything runs in parallel.**

```
              Phase 3 shared package (Person A)
                           │
       ┌─────────────┬─────┴───────┬─────────────┬─────────────┐
       ▼             ▼             ▼             ▼             ▼
   Baselines      LightGBM    Transformer       GCN       ConvLSTM / U-Net
   (Person A)    (Person B)   (Person C)    (Person D)     (Person E)
       │             │             │             │             │
       └─────────────┴─────────────┴─────────────┴─────────────┘
                           │
              shared prediction files → one comparison table
```

The design trick that makes this possible: **every model family carries its own no-space
control.** Each person's main result — *my architecture with spatial information vs. the same
architecture without it* — is self-contained and needs nothing from anyone else. Cross-family
comparison is secondary, and it comes for free because everyone writes predictions in the same
format.

There is no separate evaluation role. Everyone evaluates their own models with the shared scorer
under the universal settings below.

---

## Phase 1 — Business Understanding

- [ ] Agree the research questions:
  - **RQ1** Why precipitation rather than temperature?
  - **RQ2** Within each architecture, does spatial information help — and at which horizons?
  - **RQ3** Which mechanism carries it — fixed isotropic (GCN-iso, convolution), directional
    (upwind features, GCN-wind), or learned (attention)?
  - **RQ4** Can a spatial model forecast a county it never trained on?
- [ ] Agree up front that a clean negative counts: "space does not help this architecture at this
  horizon" is a result, because the control is clean.
- [ ] Scope: we predict ERA5's precipitation field. ERA5 precipitation is forecast-model output
  consistent with ERA5 wind, so gains from wind features may overstate transfer to observed
  rainfall. No causal claims.

## Phase 2 — Data Understanding

Already done: `ER5_data/DATA_CHECK.md`, `ER5_data/TARGET_ANALYSIS.md`.

Additions — **non-blocking, anyone, any time** (good things to do while waiting for Phase 3):

- [ ] Temperature spatial correlation on **anomalies** (diurnal and seasonal cycle removed). Raw
  temperature correlates 0.93 at 500 km partly because every county shares the same cycle; this
  checks the RQ1 argument.
- [ ] Drop the 7 duplicate county pairs from the 0–25 km correlation bin.
- [ ] Precipitation autocorrelation at 1 / 3 / 6 / 12 / 24 h.
- [ ] Zero-fraction by season × hour (54% overall).
- [ ] Wind rose — does weather arrive from a consistent direction? (If not, expect upwind ≈
  nearest.)

## Phase 3 — Data Preparation  ⛔ the only blocking step

**Owner: Person A.** Shipped in two drops so others are blocked for as short a time as possible.

### Drop 1 — unblocks everyone's model development

- [ ] **Shared loader** — one function every model imports (interface below).
- [ ] **Temporal split:** 2020 + 2021 for development; validation = blocked weeks sampled across
  all of 2021 (not just the second half, which misses the spring severe-weather season); 2022 =
  test. 3-day embargo at each boundary.
- [ ] **Targets:** per-hour increments for horizons 1, 3, 6, 12, 24 h (predict increments, then
  cumulative-sum, so totals stay monotone in the horizon); occurrence labels with a threshold that
  scales with horizon.
- [ ] **Own-history features:** 8 variables × 72 h, cyclic hour-of-day and day-of-year, lat, lon.
- [ ] **Conventions:** `lon − 360`; clip precipitation at 0; `log1p` on precipitation inputs (do not
  z-score a 54%-zero variable); scalers fit on training data only.
- [ ] **Shared scorer + prediction file format** (below), including the block bootstrap so nobody
  re-implements the statistics.
- [ ] **Hurdle-head reference** — ~20 lines, optional to use, there so nobody has to reinvent it.

### Drop 2 — needed only for the spatial variants

- [ ] **Nearest-5** county indices by haversine distance.
- [ ] **Upwind-5** county indices per timestep: average u, v over the lag window; displacement
  = τ · 3600 · (u, v) m, ÷ 111 320 for latitude, ÷ (111 320 · cos φ) for longitude, sign −τ; wind
  only from ≤ t; points displaced outside Georgia fall back to nearest-5 and are flagged.
- [ ] **Graph and grid artefacts:** distance matrix, distance-weighted adjacency, 18×19 grid mask
  (152 of 342 cells occupied).
- [ ] **Elevation** (not in ERA5 — SRTM lookup) and rainfall climatology as static features.
- [ ] **Spatial folds** for RQ4: five contiguous north-to-south bands with a 50 km buffer excluded
  from training; the 7 duplicate county pairs kept in the same fold.

Everyone can start building on Drop 1. Only the "with space" variants need Drop 2.

## Phase 4 — Modelling  ✅ fully parallel

Each person owns one family. Each family has a **with-space** variant and a **no-space control**
that is identical except for the spatial component.

| person | family | with-space variant(s) | no-space control |
|---|---|---|---|
| **A** | **Baselines** | Lagrangian persistence (advect the current field along the wind) | persistence · 24 h persistence · month×hour climatology · ridge/logistic on own history |
| **B** | **LightGBM** | own + nearest-5 features · own + upwind-5 features | own-history features only |
| **C** | **Transformer** | time-token encoder per county + one attention layer across the 159 counties | same model, attention masked to self, own-history input only |
| **D** | **GCN** | GCN-iso (distance-weighted adjacency) · GCN-wind (directed, wind-weighted adjacency) | same model with identity adjacency (no message passing) |
| **E** | **ConvLSTM / U-Net** | on the 18×19 grid with 3×3 kernels | same model with 1×1 kernels (no spatial receptive field) |

Notes per family:

- **C:** if neighbour features are also in the input, masking attention alone is *not* a no-space
  control — the control must be masked attention **and** own-history input only.
- **D:** dense 159 × 159 adjacency is a few lines of PyTorch; no graph library needed (and PyG
  scatter ops don't run on Apple MPS).
- **E:** the 7 county pairs sharing a grid cell get identical predictions by construction; empty
  grid cells must be masked out of the loss.
- **B** is the cheapest place to test upwind vs nearest — worth running early and sharing the
  result, since it tells C, D and E whether wind-direction variants are likely to matter. This is
  information, not a gate: nobody has to wait for it.
- **A** gets the lighter modelling load because Phase 3 is front-loaded. A also writes the RQ1
  section and, at the end, runs the shared scorer over everyone's prediction files to produce the
  combined table — a five-minute job that blocks no one.

## Phase 5 — Universal evaluation settings

**Everyone follows these on their own models.** Following them is what makes the results
comparable without anyone coordinating.

| setting | rule |
|---|---|
| **Data** | the shared loader only — no private preprocessing |
| **Tuning** | training and validation data only |
| **Test set** | 2022, run **once**, after your model is final. (It was already touched once for target selection; say so in the report.) |
| **Horizons** | 6 h is primary and required. 1, 3, 12, 24 h for at least your best with-space variant and your control |
| **Required runs** | with-space variant(s) **and** the no-space control, at the same tuning budget |
| **Seeds** | 3 for your headline variant and control; 1 is fine for extra variants |
| **Metrics** | via the shared scorer: amount RMSE (with and without the top 1% of events — Hurricane Ian's remnants in Sept 2022 will otherwise dominate), MAE flagged; occurrence AUROC, AUPRC, Brier, ECE |
| **Aggregation** | per county, then averaged — never pooled over rows. Report the worst county too |
| **Uncertainty** | the scorer's block bootstrap over weeks, resampled jointly across all counties (159 strongly correlated counties are only ~20–40 effective samples; per-county paired tests overstate significance) |
| **RQ4 hold-out** | spatial families (B, C, D, E) run once on the five shared spatial folds |
| **Compute** | report parameter count, training time, hardware |
| **Output** | one prediction file per model × horizon × split in the shared format |
| **Write-up** | your section of the report: what you built, with-space vs control, horizon curve, hold-out result |

Your main claim is **with-space vs your own control**. That comparison needs no one else's
results. At the end, Person A runs the scorer over all prediction files for the cross-family table,
with Holm correction over the pre-registered contrasts.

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
#   split    in {"train", "val", "test", "fold0", ..., "fold4"}
#   returns  x_seq      [T, 159, 72, F]   own history
#            x_static   [159, S]          lat, lon, elevation, climatology
#            nbr_idx    [159, 5]          nearest-5            (Drop 2)
#            upwind_idx [T, 159, 5]       upwind-5 per step    (Drop 2)
#            y_amount   [T, 159, H]       per-hour increments, mm
#            y_occ      [T, 159]          occurrence label
#            origin_time, county_id
```

**Prediction file** — one per model × horizon × split:

```
results/preds/<family>_<variant>__H<horizon>__<split>.parquet
columns: origin_time, county_id, p_occ, mu_amount, y_amount, y_occ
```

**Scorer**

```python
score("results/preds/gcn_iso__H6__test.parquet")   # → per-county metrics + bootstrap CIs
compare(file_a, file_b)                             # → paired difference with block bootstrap
```

---

## Dependencies

| | blocks | who waits | how long |
|---|---|---|---|
| **Phase 3, Drop 1** (A) | everyone's model training | B, C, D, E | until Drop 1 ships |
| **Phase 3, Drop 2** (A) | only the with-space variants | B, C, D, E | they can build and debug their no-space control meanwhile |

That's all. After Drop 1, no person waits on another.

**While waiting for Drop 1**, nobody is idle:

| person | can do meanwhile |
|---|---|
| **A** | building Phase 3 — ship Drop 1 first |
| **B** | prototype LightGBM on the features already in `src/task_diagnostics.py` |
| **C** | build and debug the transformer on raw `.nc` windows; get it to overfit a small batch |
| **D** | write the GCN layer against random tensors of the right shape |
| **E** | build the grid mask and ConvLSTM on raw `.nc` fields |
| **anyone** | the Phase 2 additions; related-work reading; the report skeleton |

---

## Risks

| risk | what it means | mitigation |
|---|---|---|
| Phase 3 slips | it is the only blocker | ship Drop 1 early and small; others prototype on raw `.nc` meanwhile |
| Space doesn't help one architecture | "space doesn't help this architecture at this horizon" | that is a result — the built-in control makes it clean |
| Everything ties at 1 h | expected | lead with the horizon where models separate |
| Upwind ≈ nearest | likely: 10 m wind isn't steering flow, and at 2–4 m/s a 3 h displacement is under one 28 km cell | B's early comparison tells everyone; variants stay cheap to drop |
| Someone preprocesses privately | results stop being comparable | the universal settings: shared loader only |
| Cross-family comparison is uneven (different tuning effort) | cross-family ranking is soft | primary claims are within-family; report tuning budget and parameter count |
