# Suggested project plan

*A suggestion for discussion, structured on CRISP-DM. Revised after an independent adversarial
review. Roles are Person A–E — pick whichever fits you.*

**Question.** At 0.25° county resolution, does information from other counties improve 1–24 h
precipitation forecasts — and if so, is it isotropic locality, directional transport, or neither?

**What we would claim.** Not a new architecture. Distance-weighted spatial models, wind-directed
neighbourhoods and spatial hold-out all exist (graph forecasting, semi-Lagrangian nowcasting,
spatial cross-validation); we cite them. What is ours is the **controlled design**: three spatial
mechanisms — fixed isotropic, fixed directional, learned — tested against **one shared temporal
backbone**, each isolated by a clean control, gated by a cheap falsification test, with statistics
that respect spatial dependence. A clean negative result is a finding.

---

## Contents

1. [Model names used in this plan](#model-names)
2. [CRISP-DM phases and checklist](#crisp-dm-phases)
3. [Roles](#roles)
4. [Dependencies and blocking tasks](#dependencies-and-blocking-tasks)
5. [Shared interfaces](#shared-interfaces--agree-these-first)
6. [Risks](#risks)

---

## Model names

To avoid confusion with the Person A–E roles, models have descriptive names.

| name | what it is | role in the design |
|---|---|---|
| **Baselines** | persistence · 24 h persistence · Lagrangian persistence · month×hour climatology · ridge/logistic on own history | the floor every model must beat |
| **LGBM** | LightGBM on engineered features: own / own+nearest / own+upwind | cheap test of every hypothesis; runs the gate |
| **T-local** | compact transformer, time tokens, one county at a time, own history only | **the shared temporal backbone** |
| **T-spatial** | T-local + one spatial attention layer over the 159 county tokens | learned spatial mechanism |
| **GCN-iso** | T-local + graph convolution on a fixed distance-weighted adjacency | fixed isotropic mechanism |
| **GCN-wind** | T-local + graph convolution on a fixed directed, wind-weighted adjacency | fixed directional mechanism |
| **ConvLSTM** *(optional)* | ConvLSTM / small U-Net on the 18×19 masked grid | non-graph spatial comparison |

Every spatial model shares T-local's encoder and differs only in how it mixes across counties.
That is what makes the comparisons interpretable.

---

## CRISP-DM phases

### Phase 1 — Business Understanding

- [ ] Agree the four research questions, each mapped to one figure:
  - **RQ1** Why precipitation rather than temperature?
  - **RQ2** Does cross-county information help, at which horizons, and how much relative to the
    other six variables?
  - **RQ3** Which mechanism carries it — fixed isotropic, fixed directional, or learned?
  - **RQ4** Can a spatial model forecast a county it never trained on?
- [ ] Pre-register the success criterion before any results: *a result is a result if its control
  is clean.* Negatives count. "Indistinguishable at this horizon" is itself a finding.
- [ ] Agree the scope statement: we predict ERA5's precipitation field. ERA5 precipitation is
  forecast-model output, internally consistent with ERA5 wind, so gains from wind features may
  overstate transfer to observed rainfall. No causal claims.

### Phase 2 — Data Understanding

- [x] Integrity and validation checks — `ER5_data/DATA_CHECK.md`
- [x] Initial target analysis — `ER5_data/TARGET_ANALYSIS.md`
- [ ] **Temperature on anomalies.** Remove the diurnal and seasonal cycle and redo the spatial
  comparison. Raw temperature correlates 0.93 at 500 km partly because every county shares the
  same cycle; if anomalies decorrelate fast, the RQ1 argument must be restated.
- [ ] Remove the 7 duplicate county pairs from the 0–25 km correlation bin before quoting it.
- [ ] Precipitation autocorrelation at 1 / 3 / 6 / 12 / 24 h — motivates the horizon sweep.
- [ ] Zero-fraction by season × hour (54% overall) — informs the hurdle model.
- [ ] Wind rose: does weather arrive from a consistent direction? If not, expect GCN-wind ≈ GCN-iso.
- [ ] **The gate — run before any neural spatial model is built:**
  - Lagrangian persistence (advect the current field by −τ·(u, v)) vs plain persistence
  - LGBM: own vs own+nearest vs own+upwind, at 6 h and 12 h
  - *Decision rule, agreed in advance:* if upwind does not beat nearest beyond bootstrap noise,
    GCN-wind and the upwind variants are cut and RQ3 is answered as "no directional signal in
    surface wind at this resolution." Existing diagnostics show neighbours are a second-order
    effect (+0.06 R²) next to the other variables (+0.08), so a small effect is expected.

### Phase 3 — Data Preparation

- [ ] **Conventions:** `lon − 360`; clip precipitation at 0; `log1p` on precipitation inputs (do
  not z-score a 54%-zero variable); K → °C and m → mm for reporting only.
- [ ] **Targets:** per-hour-block increments, predicted with softplus + cumulative sum so that
  totals are monotone in the horizon (an unconstrained multi-horizon head can output a 6 h total
  larger than the 12 h total). Occurrence thresholds scale with the horizon — > 1 mm in 1 h is
  only a ~3% base rate.
- [ ] **Temporal split:** 2020 + 2021 for development. Validation = blocked weeks sampled across
  all of 2021 (not the second half only, which has no spring severe-weather season). 2022 is the
  final test, **used exactly once** for the final table. 3-day embargo at every boundary.
  Note in the report that 2022 was already used once, for target selection.
- [ ] **Spatial folds** (RQ4): buffered contiguous blocks — e.g. five north-to-south bands with a
  50 km buffer excluded from training. Not random folds: those leave every held-out county a
  28 km neighbour at correlation ≈ 0.9. The 7 duplicate pairs stay in the same fold.
- [ ] **Freeze a specification, not a table.** A fully materialised feature table would be
  ~15 GB. Freeze instead: split indices, feature definitions, neighbour index arrays, scaler
  statistics. One shared loader builds windows on the fly.
- [ ] **Features:** own 8 variables × 72 h; cyclic hour-of-day and day-of-year; lat, lon;
  **elevation (not in ERA5 — source from SRTM)**; rainfall climatology; nearest-5 counties by
  haversine distance.
- [ ] **Upwind neighbours:** average u, v over the lag window; displacement
  = τ · 3600 · (u, v) metres, ÷ 111 320 for latitude, ÷ (111 320 · cos φ) for longitude, sign
  −τ (correct for ERA5's vector convention); wind only from ≤ t. Points displaced outside Georgia
  fall back to nearest-5 and are flagged. Caveat to document: 10 m wind is not steering flow, and
  at 2–4 m/s a 3 h displacement is less than one 28 km grid cell — at short horizons upwind ≈
  nearest.
- [ ] **Graph artefacts:** haversine distance matrix; distance-weighted adjacency (GCN-iso);
  directed wind-weighted adjacency per timestep (GCN-wind); 18×19 grid mask, 152 of 342 cells
  occupied (ConvLSTM).

### Phase 4 — Modelling

- [ ] **Baselines** including Lagrangian persistence.
- [ ] **LGBM** — own / nearest / upwind at all five horizons.
- [ ] **T-local** — the shared backbone. Dense attention, MPS-friendly.
- [ ] **T-spatial**, four control cells:

  | | own-history input only | + neighbour input |
  |---|---|---|
  | **attention masked to self** | ← *the true no-space control* | features only |
  | **full attention** | attention only | both |

  Masking attention alone is not a space ablation if neighbour features are still in the input.
  Only the masked + own-only cell is a clean control.
- [ ] **GCN-iso** and **GCN-wind** on the T-local backbone. Dense 159 × 159 adjacency — a few lines
  of PyTorch, no graph library needed.
- [ ] **Hurdle head** on every learned model: occurrence gate at > 0 mm, conditional amount on the
  same support. Point forecast for RMSE = p · μ.
- [ ] **Seeds:** 3 on the headline cells, 1 on ablations.
- [ ] **ConvLSTM** — optional; not load-bearing for any RQ.
- **Not doing:** GAT (a graph-attention network on k-NN is a hard-masked T-spatial — it would test
  the same thing twice); history-length ablation; CRPS (needs a full distribution).
- **Compute:** ~25 neural runs at 20–60 min on a laptop ≈ 1–2 days before debugging. T-spatial
  trains on ~13k spatial snapshots, not millions of samples — expect overfitting; dropout and
  early stopping are mandatory.

### Phase 5 — Evaluation

- [ ] Report per horizon (1, 3, 6, 12, 24 h), **per county then averaged**, and per season.
- [ ] Amount: RMSE **with and without the top 1% of events** (Hurricane Ian's remnants in
  Sept 2022 will otherwise dominate), MAE flagged (it rewards forecasting zero).
  Occurrence: AUROC, AUPRC, Brier, ECE.
- [ ] Uncertainty: block bootstrap over **weeks, resampled jointly across all counties**. The 159
  counties are strongly correlated (perhaps 20–40 effective samples), so per-county paired tests
  would overstate significance. Spatial claims: bootstrap over the contiguous blocks.
- [ ] Holm correction over the pre-registered contrasts:
  - T-spatial full vs masked + own-only *(does space help at all?)*
  - GCN-wind vs GCN-iso *(directional vs isotropic)*
  - T-spatial vs GCN-iso *(learned vs fixed)*
  - best spatial model vs LGBM *(does any of this beat a strong tree model?)*
- [ ] Compute table on documented hardware. Worst county alongside every mean. Attention maps:
  does T-spatial learn to look upwind without being told?

### Phase 6 — Deployment / Reproducibility

- [ ] One shared loader and one frozen specification; every model imports them.
- [ ] Per-county predictions committed for every model, so anyone can re-score.
- [ ] `what_<yourname>_did.md` per person (see README housekeeping).
- [ ] `run_all.sh`; report built from `results/`, one section per RQ.

---

## Roles

Each person owns one deliverable end to end — code, results, and that section of the report —
plus one cross-cutting duty.

| person | owns | cross-cutting duty |
|---|---|---|
| **A — Data** | Phase 3 end to end: shared loader, frozen spec, both splits, all features including upwind and elevation, the Phase 2 EDA additions. Later: RQ1 write-up; ConvLSTM if time allows | data authority — any change to features or splits goes through A |
| **B — Evaluation** | Baselines incl. Lagrangian persistence; the gate (with C); the scorer, bootstrap and Holm machinery; the final 2022 test, run once | report integration, RQ framing, `results/` layout |
| **C — Trees** | LGBM at all horizons; the hurdle-head reference implementation | runs the gate with B and owns the RQ3 verdict on upwind vs nearest |
| **D — Transformers** | T-local (the shared backbone) and T-spatial with its four control cells | parameter counts and the compute table |
| **E — Graphs** | GCN-iso and GCN-wind on the T-local backbone; the RQ4 county hold-out on T-spatial and the GCNs | all figures: per-county error maps, attention maps, error-vs-horizon curves |

Load is roughly even: A and B are front-loaded, D and E back-loaded, C bridges. If the gate cuts
the upwind work, C's freed time goes to extra seeds on the headline cells.

Three of the five roles are not models. The gate, the statistics and the frozen specification are
what make the model comparisons mean anything — the independent review found that without them
the headline result would have been uninterpretable.

---

## Dependencies and blocking tasks

### Blocking tasks — these hold other people up

| # | task | owner | blocks | why |
|---|---|---|---|---|
| **1** | **Shared interfaces agreed** (below) | everyone, first meeting | everything | lets people build in parallel against stubs instead of waiting |
| **2** | **Frozen spec + shared loader** | A | all final training (B, C, D, E) | every model must read identical inputs |
| **3** | **Split indices** (temporal) | A | B's scorer; all training | nobody can train or score without them |
| **4** | **Upwind index arrays** | A | the gate (B, C); GCN-wind (E) | the gate needs them; GCN-wind is built on them |
| **5** | **Scorer + prediction file format** | B | comparable results from C, D, E | results that are not in the shared format cannot enter the comparison |
| **6** | **The gate verdict** | B + C | GCN-wind (E); upwind variants (C, D) | decides whether that work happens at all |
| **7** | **Hurdle-head reference** | C | final heads in D and E | everyone uses the same head so differences come from the spatial part |
| **8** | **T-local backbone** | D | T-spatial (D); GCN-iso, GCN-wind (E) | every spatial model is T-local + one mixing layer |
| **9** | **Spatial folds** | A | RQ4 hold-out (E) | — |
| **10** | **All models frozen** | C, D, E | final 2022 test (B) | 2022 is used exactly once |
| **11** | **Final 2022 test** | B | final report | — |

### Critical path

```
interfaces agreed → A: frozen spec + loader → D: T-local backbone → E: GCNs  ┐
                                                                  D: T-spatial ┼→ B: final 2022 test → report
                 A: upwind arrays → B + C: gate ──────────────── E: GCN-wind  ┘
```

**A and D are on the critical path.** A slip in either delays everyone downstream; if either is
stuck, the others should help there first.

```mermaid
flowchart LR
    I[Interfaces agreed<br/>everyone] --> S[Frozen spec + loader<br/>A]
    S --> SP[Split indices<br/>A]
    S --> UW[Upwind arrays<br/>A]
    S --> SF[Spatial folds<br/>A]
    SP --> SC[Scorer + format<br/>B]
    UW --> G{Gate<br/>B + C}
    SP --> G
    S --> TL[T-local backbone<br/>D]
    S --> LG[LGBM<br/>C]
    LG --> HH[Hurdle-head reference<br/>C]
    TL --> TS[T-spatial ×4 cells<br/>D]
    TL --> GI[GCN-iso<br/>E]
    G -- upwind beats nearest --> GW[GCN-wind<br/>E]
    G -- no directional signal --> CUT[cut GCN-wind<br/>C adds seeds]
    HH --> TS
    HH --> GI
    HH --> GW
    SF --> HO[RQ4 hold-out<br/>E]
    TS --> HO
    GI --> HO
    SC --> FT[Final 2022 test<br/>B, once]
    TS --> FT
    GI --> FT
    GW --> FT
    LG --> FT
    FT --> R[Report<br/>B integrates]
```

### What each person can do while blocked

Nobody needs to sit idle waiting for blocking tasks 2–3. Build against the agreed interfaces with
temporary data, then swap in the real loader when it lands.

| person | waiting on | can do meanwhile |
|---|---|---|
| **A** | nothing — A unblocks others | start immediately; ship the split indices first, the rest of the spec second |
| **B** | split indices (3) | Lagrangian persistence and climatology baselines straight from the `.nc` files; write the block-bootstrap and Holm code against a synthetic predictions file in the agreed format |
| **C** | frozen spec (2), upwind arrays (4) | prototype LGBM on the features already built in `src/task_diagnostics.py`; write the hurdle head; tune on 2020–21 with a temporary split |
| **D** | frozen spec (2) | build and debug T-local on raw `.nc` windows; get it overfitting a small batch; settle the architecture and parameter count |
| **E** | T-local backbone (8), gate (6) | build the distance-weighted adjacency and the GCN layer against random encoder outputs of the agreed shape; prepare the figure code against a synthetic predictions file |

### Non-blocking work — anyone, any time

- Phase 2 EDA additions (temperature anomalies, autocorrelation, zero-fraction, wind rose)
- The RQ1 write-up from `ER5_data/TARGET_ANALYSIS.md`
- Elevation lookup from SRTM (needed before the spec freezes, but not urgent)
- Related-work section of the report

---

## Shared interfaces — agree these first

Agreeing these four things at the first meeting is what lets everyone build in parallel.

**1. Loader.** One function, used by every model:

```python
load(split: str, horizon: int) -> dict
#   split    in {"train", "val", "test", "fold0", ..., "fold4"}
#   returns  x_seq      [T, 159, 72, F]   own history, 72 h × F features
#            x_static   [159, S]          lat, lon, elevation, climatology
#            nbr_idx    [159, 5]          nearest-5 county indices
#            upwind_idx [T, 159, 5]       upwind-5 county indices
#            y_amount   [T, 159, H]       per-hour increments, mm
#            y_occ      [T, 159]          occurrence label for this horizon
#            origin_time, county_id
```

**2. Backbone.** T-local exposes `encode(x_seq [B, N, L, F]) -> [B, N, d]`. Every spatial model
takes that `[B, N, d]` tensor and mixes across the N counties. Nothing else changes.

**3. Hurdle head.** Takes `[B, N, d]`, returns `p_occ [B, N]` and `mu_increments [B, N, H]`
(softplus, cumulative-summed downstream).

**4. Prediction files.** One parquet per model, horizon and split:

```
results/preds/<model>__H<horizon>__<split>.parquet
columns: origin_time, county_id, p_occ, mu_amount, y_amount, y_occ
```

B's scorer reads only these files. A result that is not in this format cannot be compared.

---

## Risks

| risk | what happens | mitigation |
|---|---|---|
| T-spatial does not beat T-local | answer is "cross-county information does not help at this resolution" | the masked + own-only control makes that a finding, not a failure |
| Everything ties at 1 h | expected | lead the report with the horizon where models separate |
| Upwind ≈ nearest | likely, for the physical reasons in Phase 3 | the gate detects it before GCN-wind is built |
| Five people, inconsistent preprocessing | comparisons become meaningless | blocking task 2 — the frozen spec — comes first |
| 2022 contamination | it was used once for target selection | say so in the report; do not touch it again until the final table |
| Critical-path slip (A or D) | everyone downstream waits | others help on the critical path first; build against stubs meanwhile |
