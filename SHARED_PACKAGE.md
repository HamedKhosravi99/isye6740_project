# Shared package — Phase 3 of the plan

The one step everyone else waited on: one loader, one set of splits, one set of spatial
artefacts and one scorer. Under the plan's universal settings (Phase 5), **models use only this
for data and scoring** — that is what makes everyone's results comparable without anyone
coordinating.

```bash
git lfs pull                       # the .nc data (and committed prediction files)
pip install -r requirements.txt
python -m pytest tests/ -q         # 33 checks, about a minute, no network
python src/baselines.py            # worked example: two baselines → prediction files → scores (val)
```

Work from the repo root (`from src.data import load`). From a notebook in a subfolder, first run
`import sys; sys.path.insert(0, "..")`.

---

## Quick start

```python
from src.data import load, tabular, fold, cold_start
from src.score import save_predictions, score, compare

d = load("train", horizon=6)            # also "val", "test", "test_common"
x = d["x_seq"][batch_idx]                # [B, 159, 72, 8] — per-county sequences (LSTM, transformer)
y = d["y_total"][batch_idx]              # [B, 159] mm over the next 6 h
A = d["adjacency_distance"]              # [159, 159] dense graph (GCN)
W = d["wind_adjacency"](batch_idx)       # [B, 159, 159] shared upwind kernel, rows sum to 1
F = d["wind_frame"](batch_idx)           # [B, 159, 159, 2] along/cross-wind km (WCA, N1)

t = tabular("train", horizon=6, nbr="upwind")   # trees: named columns, one row per (origin, county)

v = load("val", horizon=6)
path = save_predictions(v, p_occ=P, mu_total=M, family="lgbm", variant="upwind", seed=0)
print(score(path))                       # per county → mean, 95 % block-bootstrap CI, worst county
print(compare([a0, a1, a2], [b0, b1, b2]))   # paired difference, seeds averaged, p-value
```

Grid models (Person E): `spatial.to_grid(x[..., 159])` → `[..., 18, 19]`, `spatial.from_grid`,
`spatial.grid_mask()` (mask empty cells out of the loss). Inside a torch model:

```python
r, c = (torch.as_tensor(a, device=dev) for a in spatial.grid_index().T)
grid = x.new_zeros(B, C, 18, 19); grid[:, :, r, c] = x_counties     # [B, C, 159] → grid
y_counties = conv(grid)[:, :, r, c]                                 # grid → [B, C', 159]
```

`torch.utils.data` workers are fine: `x_seq` pickles as its 0.12 GB base array (each spawned
worker takes a few seconds to start on macOS). Checked on Apple MPS: a GCN + LSTM with the hurdle
head, attention with the upwind-kernel bias, and grid convolution all run in float32.

---

## What `load(split, horizon)` returns

All arrays are float32, int64 or bool — ready for torch, Apple MPS included.

| key | shape | |
|---|---|---|
| `x_seq` | `[n, 159, 72, 8]` lazy | 72 h ending at the origin (step 71 = origin hour). Channels `tp t2m d2m u10 v10 msl tcc tcwv`. **tp is always log1p(mm)**; the rest °C, m/s, hPa, 0–1, kg m⁻². Z-scored with train statistics (`standardize=False` skips only the z-scoring). Index batches: the whole array would be several GB |
| `x_time` | `[n, 4]` | sin/cos of UTC hour-of-day and day-of-year at the origin |
| `x_static` | `[159, 6]` | `static_names`: lat, lon, elevation_m, orography_std_m, land_sea_mask, lake_cover. `climatology=True` adds the train-split rain climatology (see RQ4 before using it) |
| `y_amount` | `[n, 159, H]` | per-hour increments, mm — cumsum gives monotone totals |
| `y_total` | `[n, 159]` | mm over (t, t + H] |
| `y_occ` | `[n, 159]` | `y_total > H/6` mm — 1 mm in 6 h |
| `nbr_idx` | `[159, 5]` | nearest 5 distinct grid cells |
| `upwind_idx`, `upwind_outside` | `[n, 159, 5]`, `[n, 159]` | upwind 5 at each origin; fallback-to-nearest flag (17 % of rows) |
| `wind_frame(i)` | `[..., 159, 159, 2]` | along (> 0: j downwind of i) and cross-wind (> 0: j left of the wind) offset, km, in county i's wind |
| `wind_adjacency(i)` | `[..., 159, 159]` | the shared upwind kernel A = rownorm(W + I), W[i, j] = max(0, cos(towards j, upwind)) · exp(−(d/50 km)²) for d ≤ 100 km |
| `adjacency_distance` | `[159, 159]` | exp(−(d/50 km)²), zero beyond 100 km and on the diagonal |
| `distance_km` | `[159, 159]` | great-circle distance between grid points (WCA's third input) |
| `origin_idx`, `origin_time`, `county_id`, `threshold_mm`, `scalers`, `fold`, `fold_counties` | | |

`i` in `wind_frame(i)` / `wind_adjacency(i)` is a **position in the split**, like `x_seq[i]`
and `y_total[i]`. The functions in `src.spatial` take absolute hour indices
(`d["origin_idx"][i]`) instead.

`load(..., stride=6)` keeps 4 origins a day, rotating through the hours (cheaper tuning for
expensive models). `tabular(split, horizon, nbr=None | "nearest" | "upwind")` gives the same data
flat: `tp_l{0,1,2,3,6,12,24}`, `tp_sum6`, `tp_sum24` (log1p mm), the other seven channels at lags
0, 3, 6, 24, time and static columns; with `nbr`, the neighbours' rain `n{1..5}_tp_l{0,1,3,6}` and
their mean. About 0.6 GB for train (2.0 M rows); `stride=` and `counties=` subsample.

**The no-space control, for every family:** the county's own `x_seq`, `x_time` and own
physical static fields — `tabular(nbr=None)` — and nothing derived from other counties (no
neighbour inputs, no graph or attention mixing, no interpolated climatology). The with-space
variant adds spatial inputs and changes nothing else.

---

## Conventions — and why

| | rule | evidence |
|---|---|---|
| **Timing** | `total_precipitation[t]` is the rain in the hour *ending* at `time[t]`, so it is known at origin t. The target is hours t+1 … t+H | ERA5 builds hourly rain from forecasts started at 06 and 18 UTC. The hour-to-hour correlation drops to 0.589 between stamps 06→07 (0.863 and 0.857 on either side) and to 0.441 at 18→19, the lowest of the day — where the switch falls under the hour-ending convention (other low values are the evening convective cycle). Tested |
| **Splits** | train = 2020–21 minus validation and embargo (12 724 origins); val = 13 weeks, every 4th 7-day block of 2021, all 12 months (2 184); test = 2022 (8 736) | |
| **Embargo** | 96 h, symmetric. No hour of data is in both a training sample (72 h input + 24 h target) and a validation or test sample. Costs 16.8 % of training origins (a one-sided purge would cost 10 % with a weaker guarantee) | tested |
| **test_common** | 4 origins a day (1 456), shifted one hour each day so every UTC hour is equally represented | a fixed 00/06/12/18 subset puts half the origins on the 06/18 forecast seam: persistence AUROC at 1 h is 0.935 there vs 0.956 over all hours (2020–21) |
| **Horizons** | 1, 3, 6, 12, 24 h on the *same* origins, so horizon curves compare like with like | tested |
| **Occurrence** | total > H/6 mm. Base rates 2020–21: 0.12 (1 h), 0.14, 0.16 (6 h), 0.19, 0.23 (24 h) | fixed 1 mm would run from 0.05 to 0.39 |
| **No refit** | the final model is the one trained on train with tuned hyper-parameters | one rule for everyone |
| **Fitted statistics** | scalers and climatology from train only; with `fold=k`, from that fold's training counties only | tested |
| **Geometry** | ERA5 grid points the data were sampled at, not county centroids. 7 twin pairs share a cell (distance 0); neighbour lists skip the own cell and count a twin pair once | tested |

**Limitations to state in the report.** We forecast ERA5's precipitation, which is forecast-model
output consistent with ERA5 wind (wind features may look better than they would against
gauges). ERA5 analyses at hour t come from a 12-hour 4D-Var window, so inputs at t carry some
information from observations up to ~12 h later — skill is somewhat optimistic relative to real
time. The 06/18 UTC forecast seam is part of the target; hour-of-day features will learn it.

---

## Spatial artefacts (`data/spatial/`, read via `src/spatial.py`)

Provenance and checksums: [`data/spatial/README.md`](data/spatial/README.md). Rebuild with
`python src/build_spatial.py` (needs `gcsfs` and `zarr` only if the ERA5 static file is missing).

| artefact | for | |
|---|---|---|
| `distance_km()`, `adjacency_distance.npy` | D, C, everyone | great-circle distance between grid points; Gaussian weights |
| `adjacency_contiguity.npy` | E (CAR/BYM), D | counties sharing a boundary (US Census 2025); symmetric, one connected component |
| `regions()` — `regions_noaa.json` | D (region-node graph), E (hierarchy), A (comparison) | NOAA's nine Georgia climate divisions, membership `[159, 9]`, region adjacency `[9, 9]`, centroids. Two twin pairs straddle divisions (Banks/Jackson, Taliaferro/Warren): identical series, different regions |
| `grid_index.npy`, `grid_mask.npy`, `to_grid` / `from_grid` | E | 18 × 19 grid, 152 occupied cells; row 0 = 35.00°N, col 0 = 85.50°W |
| `nearest(5)`, `upwind(tau=6)` | B, everyone with space | upwind: the county's own wind averaged over the last 6 h (≤ t only), upstream point −6 h · wind, nearest 5 distinct cells to it; more than 25 km outside Georgia → nearest-5 and flagged (17 % of rows — this dilutes an upwind-vs-nearest contrast; report it). Computed in seconds, not stored |
| `wind_frame`, `wind_adjacency` | C (N1), D (GCN-wind) | one shared kernel: D propagates with A; C's fixed-kernel WCA ablation uses log A as a frozen attention bias, and softmax(log A) = A exactly |
| `static.parquet` | everyone | ERA5 elevation (surface geopotential ÷ g, 6–796 m), orography std, land-sea mask, lake cover — same grid as the data |
| `folds.json`, `fold(k)` | RQ4 | 5 contiguous latitude bands of whole grid rows (fold 0 = north; 29–36 test counties each), 50 km buffer excluded from training, twins together |
| `cold_start.json`, `cold_start(K)` | N2 | see below |

### RQ4 — spatial hold-out

For fold k, pass `fold=k` to `load`/`tabular`, then:

- **train** on `train` origins × `fold(k)["train"]` counties;
- **tune / early-stop** on `val` origins × the same training counties — never on held-out
  counties;
- **predict** `test_common` origins × `fold(k)["test"]` counties; concatenate the five folds into
  one file with `split="spatial"`.

Held-out counties' **labels are never used**; their **inputs are available throughout**, in
training and at test time — the gridded weather exists everywhere, only the target at that
county is unseen (a transductive setting; every family follows it identically). Buffer
counties: inputs yes, labels no. Climatology is off by default; with `climatology=True` and
`fold=k`, held-out counties get the inverse-distance mean of nearby training counties — spatial
information, so not in a no-space control.

### N2 — cold start

`cold_start(K, horizon, split="test" | "val")`, K = 24, 72 or 168:

- **test:** 12 episodes in 2022, one a month; evaluation origins from the 8th to the 21st, 4 a
  day rotating (672 per county); files `split="cold24"`, `"cold72"`, `"cold168"`.
- **val:** 13 episodes, one per validation week — tune every N2 choice here, never on test.
- **history** = the K hours just before the evaluation start e0, so every K is scored on the same
  rows. `history` origins have targets that end by e0; a head that predicts all 24 hours must
  take its labels from `history_targets(ep["history"], cutoff=ep["e0"])` (NaN after e0).
- **loading an episode:** `load(split, H, origin_idx=ep["history"])` (or `tabular(...)`) gives the
  inputs and labels at the history origins; `origin_idx=ep["eval"]` the evaluation inputs. For the
  history, take only the new county's labels (`tabular(..., counties=[c])`) — the other counties'
  labels at those hours are 2022 labels of another county, which the information set excludes.

**Information set** (the same for TabPFN, LightGBM and the spatial models): the new county's K
labelled hours; every county's inputs up to each origin; labelled examples from the train split
of the fold's training counties. Not allowed: any 2022 label of another county, or anything
carried from one episode to the next. A county is new when its fold is held out.

---

## Prediction files and the scorer

`results/preds/<family>_<variant>__H<h>__<split>[__s<seed>].parquet`, one row per (origin, county):
`origin_time, county_id, p_occ, mu_total, y_total, y_occ`. Family and variant use letters, digits
and hyphens (`gcn-iso_lstm`, not `gcn_iso_lstm`). `save_predictions` builds the file from a
`load()` or `tabular()` dict. A model that predicts only occurrence or only amount leaves the
other column all-NaN. Splits: `val`, `test`, `test_common`, `spatial`, `cold24/72/168`.

Every file is validated first: no duplicate rows; **every row of the split present** (same rows
for every model); `y_total`/`y_occ` equal to the loader's truth — a file whose labels are off by
an hour is rejected, with the size of the shift.

| metric | use |
|---|---|
| RMSE, AUROC, AUPRC (average precision), Brier | **headline** — rank and contrast with these |
| ECE (10 bins) | diagnostic — pooled over all rows; per-county ECE has a noise floor of ≈ 0.02 even for a calibrated forecast |
| bias | diagnostic |
| MAE | descriptive — not a proper score for a mean forecast of zero-inflated rain |
| RMSE without the top 1 % | descriptive — it drops rows by their *observed* value, which rewards shrunken forecasts (the forecaster's dilemma); never a contrast or tuning target |

- **Aggregation:** per county, then the mean over counties; the worst county alongside.
- **Uncertainty:** 7-day blocks from 1 January, resampled jointly across counties, 1 000
  replicates with a fixed seed — the same draws for every file on the same rows, so `compare` is
  paired. Point estimates are the full-sample statistics.
- **Seeds:** pass a list of seed files to `score` or `compare`; metrics are averaged over seeds
  within each replicate, and `seed_sd` reports the spread.
- **`compare(a, b)`:** difference of the county-mean metric, 95 % CI, and a two-sided p-value
  from the bootstrap standard error (continuous, so Holm works with many contrasts).
- **`season="DJF" | "MAM" | "JJA" | "SON"`:** scores only those origins, bootstrapping within
  them (N4, RQ5).
- **`holm(p)`, `score_all()`:** for the pre-registered contrasts and the cross-family table.

Speed: ~3 s for a test_common file, ~30 s for full test.

**What to commit:** your `test_common`, `spatial` and `cold*` files, plus the matching `val` file
(needed for conformal calibration). `.parquet` files under `results/preds/` go through Git LFS
automatically.

### Reference numbers (validation, 6 h)

| | RMSE mm | AUROC | AUPRC | Brier |
|---|---|---|---|---|
| persistence | 2.097 | 0.687 | 0.285 | 0.147 |
| month × hour climatology | 1.870 | 0.632 | 0.241 | 0.115 |
| *wiring check:* logistic regression on `tabular()` own features | | 0.930 | 0.669 | |
| *wiring check:* LightGBM (300 trees, untuned) on the same features | | 0.935 | 0.697 | |

If an own-history model of yours is far below 0.93 AUROC on val, check the pipeline before the
model. AUROC here is per county, then averaged — pooling rows across counties gives a higher,
not comparable number. Validation has 13 blocks, so its CIs are wide (± 0.03 AUROC).

---

## The instructor's notes, as far as Phase 3 is concerned

| note | provided |
|---|---|
| distance of the specific counties | `distance_km`, `adjacency_distance` |
| divide the map into regions — regions as nodes — adjacent regions | NOAA regions: membership, region adjacency, centroids; county contiguity |
| look at how Google DeepMind predicts weather | the pieces for a coarse region layer in the spirit of GraphCast's mesh (county ↔ region membership, region adjacency), with distance and wind-frame offsets as edge features. For 1–24 h precipitation, DeepMind's nowcasting model DGMR (Ravuri et al., *Nature* 2021) is the closer reference |
| start with GNN and LSTM together | `x_seq[idx]` is already `[B, 159, 72, F]` — an LSTM per node — plus dense adjacencies |
| boosting and random forest — how they fit the data | `tabular()` with named columns, for SHAP / importance |
| uses beyond prediction | per-county scores with county ids → skill maps |

Hurdle head (optional): `src/heads.py` — gate at the occurrence threshold, mean
μ = p·E[Y|wet] + (1−p)·E[Y|dry].
