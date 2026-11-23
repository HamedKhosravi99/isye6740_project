# What Vivian did — weather project (Role A)

Everything is in [`Vivian_Role-A/`](Vivian_Role-A/); write-up and results:
[`Vivian_Role-A/README.md`](Vivian_Role-A/README.md). Run on a laptop; every choice made on
validation, then one frozen test run (2026-11-23).

- **Baselines** — persistence, 24-h persistence, month × hour climatology, rate and Lagrangian
  persistence, all horizons, `results/preds/baseline_*`.
- **Regions** — spectral clustering, k-means / Gaussian mixture on EOF loadings, Ward on
  touching counties, against NOAA's nine divisions and a location-only reference; per season.
  Learned regions for D and E in `Vivian_Role-A/artefacts/` (same layout as
  `data/spatial/regions_noaa.json`).
- **Regimes** — 12 regimes from a Gaussian mixture on EOFs of the statewide non-precipitation
  state; catalogue and composites; hourly regime probabilities in
  `Vivian_Role-A/artefacts/regimes.npz`.
- **Models** — linear own / + local / + global / + both, regime mixture of experts, low-rank
  EOF + VAR model, and the same four-way contrast with one fixed boosted-tree model (3 seeds,
  all horizons); RQ4 on the five spatial folds. Prediction files `glm_*`, `moe_*`, `lowrank_*`,
  `hgb_*`.
- **RQ1 section** and the Phase 2 additions (temperature anomalies, autocorrelation, zero
  fraction, wind rose) — in the Role A README.
- **Combined table** — `python Vivian_Role-A/11_combined_table.py` scores every prediction file
  in `results/preds/`; re-run it as other roles' files land.

**Found:**
- Rain at the nearest cells helps at 1–3 h; a statewide rain summary helps at every horizon and
  replaces it from 6 h (Holm-significant; details in the README).
- Weather regimes add nothing to a county's own variables — they are those variables,
  compressed. Useful only as a gate for linear experts.
- The season hypothesis (global matters more in summer) is not supported: both kinds of
  information help more in winter.
- Regions learned from rain beat NOAA's divisions on held-out weeks but are no better than
  regions drawn from coordinates alone.

**Touched outside my folder:** `.gitignore` (two lines for my model files and logs), one row in
the root `README.md`, this file. A `.venv/` and `data/external/` (county outlines for maps) are
local and git-ignored.
