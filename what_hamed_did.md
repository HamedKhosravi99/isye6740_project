# What Hamed did — weather project

*(The earlier GeoTabShift work is in [`geotab/what_hamed_did.md`](geotab/what_hamed_did.md).)*

- **Data check** — [`ER5_data/DATA_CHECK.md`](ER5_data/DATA_CHECK.md): loads, no gaps, matches
  NOAA climatology; seven county pairs share a grid cell.
- **Target analysis** — [`ER5_data/TARGET_ANALYSIS.md`](ER5_data/TARGET_ANALYSIS.md):
  temperature vs precipitation, neutral report; `src/task_diagnostics.py`.
- **Seasonal structure and regimes** (evidence for N4) — `src/structure_diagnostics.py`.
- **Suggested plan** — [`suggested-plan.md`](suggested-plan.md).
- **Phase 3 shared package — both drops, so nobody waits** — how to use it:
  [`SHARED_PACKAGE.md`](SHARED_PACKAGE.md). Loader, splits, targets and tabular view
  (`src/data.py`); spatial artefacts and functions (`src/spatial.py`, `data/spatial/`); scorer
  with paired block bootstrap (`src/score.py`); hurdle head; baselines; 33 tests.
- **Found while building it:**
  - precipitation at hour t is the rain in the hour *ending* at t (forecast-switch test), so it
    is a legal input at the origin;
  - a 3-day embargo is not enough for 72 h inputs + 24 h targets → 96 h;
  - elevation is in ERA5 itself, no external DEM needed;
  - Hurricane Ian was minor here; 2022's extremes are 16 Jan and Tropical Storm Nicole (11 Nov);
  - occurrence threshold H/6 mm keeps base rates at 0.12–0.23 across horizons;
  - a fixed 00/06/12/18 UTC test subset would put half the origins on ERA5's 06/18 UTC
    forecast seam, so the common origins rotate through the hours.
