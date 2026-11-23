# ISYE 6740 — Project repository

**Current project: ERA5 hourly weather for all 159 Georgia counties, 2020–2022 — forecasting
precipitation 1–24 h ahead.** Earlier work (GeoTabShift) is complete and archived in
[`geotab/`](geotab/).

---

## ▶️ Start here — what everyone needs to do

**Nothing is blocking anymore.** The shared setup everyone needed first — data loading, the
train / validation / test split, neighbour / graph / grid data, and one scoring script — is done
and on `main`. You can start your model today.

**1. Get the code and the data.** The data files need `git-lfs`; without it you get the code but
no data.

```bash
brew install git-lfs && git lfs install      # once per machine (or https://git-lfs.com)
git clone https://github.com/HamedKhosravi99/isye6740_project.git   # or `git pull` if you have it
cd isye6740_project
git lfs pull
pip install -r requirements.txt
```

**2. Check it works** — 33 checks, about a minute. If they pass, you are set.

```bash
python -m pytest tests/ -q
```

**3. Pick your role** (Person A–E) in [`suggested-plan.md`](suggested-plan.md).

**4. Build your model on the shared loader** — don't preprocess the data yourself, so everyone's
results stay comparable. Full guide: [`SHARED_PACKAGE.md`](SHARED_PACKAGE.md).

```python
from src.data import load, tabular, fold, cold_start
from src import spatial
d = load("train", horizon=6)     # inputs [n, 159 counties, 72 h, 8 variables], targets, graphs
v = load("val", horizon=6)       # tune on this
```

| role | what you use |
|---|---|
| **A** regions, regimes | `load()`, NOAA regions `spatial.regions()`, `score(..., season="JJA")` |
| **B** trees, TabPFN, cold start | `tabular(..., nbr="nearest" / "upwind")`, `fold(k)`, `cold_start(K)` |
| **C** transformers, WCA | `d["x_seq"]`, `d["wind_frame"](i)`, `d["wind_adjacency"](i)`, `d["distance_km"]` |
| **D** GNN + LSTM | `d["x_seq"]`, `d["adjacency_distance"]`, `d["wind_adjacency"](i)`, `spatial.regions()` |
| **E** ConvLSTM / U-Net, Bayesian | `spatial.to_grid` / `from_grid` / `grid_mask`, `spatial.contiguity()`, `spatial.regions()` |

**5. Score it with the shared scorer, under the same rules as everyone else.**

```python
from src.score import save_predictions, score, compare
path = save_predictions(v, p_occ=P, mu_total=M, family="gcn", variant="iso", seed=0)
print(score(path))
```

- tune on **train / val only**; run the **2022 test once**, when your model is final;
- report on **`test_common`** (`load("test_common", ...)`), 6 h first, then 1 / 3 / 12 / 24 h;
- run every core model **with and without spatial information**, same tuning budget;
- **3 seeds** for your headline model and its control;
- commit your `test_common` prediction files and their `val` files (`results/preds/`, via LFS).

**6. Write a short `what_yourname_did.md`** — see Housekeeping below.

---

## 🔧 Housekeeping

A few small things that make this much easier for everyone — nothing strict, just habits
worth keeping.

**If you change something or run an analysis, it would be really helpful if you could
mention it, so nobody has to dig through the git log to work out what happened.**

1. **A short `what_yourname_did.md`** at the repo root would be lovely — just a few bullets:
   what you changed, what you ran, what you found.
2. **Adding to it as you go** is easier than writing it all up at the end. One line per
   session is plenty.
3. **Please do give everyone a heads-up** if you touch something the rest of us depend on —
   the data files, or anything others have already built on.
4. **Please don't commit large raw downloads** outside LFS.

Thanks — it makes picking the project back up weeks later far less painful.

---

## Where things are

| I want… | Go to |
|---|---|
| The weather data | [`ER5_data/`](ER5_data/) — four NetCDF files, 2020/2021/2022 and combined |
| How it was collected | [`ER5_data/01_ERA5_Data_Collection.ipynb`](ER5_data/01_ERA5_Data_Collection.ipynb) |
| Exploratory analysis | [`ER5_data/02_ERA5_Data_EDA.ipynb`](ER5_data/02_ERA5_Data_EDA.ipynb) |
| **Is the data OK?** | [`ER5_data/DATA_CHECK.md`](ER5_data/DATA_CHECK.md) — independent verification |
| **Suggested plan** | [`suggested-plan.md`](suggested-plan.md) — CRISP-DM checklist, roles A–E; the one blocking step is done |
| **Shared loader, splits, spatial data, scorer** | [`SHARED_PACKAGE.md`](SHARED_PACKAGE.md) — use it for all data and scoring |
| **Role B (Hamed): trees, random forest, TabICL, cold start** | [`Hamed_Role-B/`](Hamed_Role-B/) — code, results, figures and write-up |
| **Role A (Vivian): regions, regimes, local vs global (N4), baselines, RQ1** | [`Vivian_Role-A/`](Vivian_Role-A/) — code, results, figures and write-up |
| Earlier proposal | [`valentine_weather_proposed_project_topic.md`](valentine_weather_proposed_project_topic.md) |
| Who did what | `what_*_did.md` |
| Earlier project (archived) | [`geotab/`](geotab/) |

---

## The data

ERA5 reanalysis, aggregated to Georgia county level.

| | |
|---|---|
| Shape | `(time: 26304, county: 159)` |
| Period | 2020-01-01 00:00 → 2022-12-31 23:00, **hourly** |
| Counties | all 159 in Georgia (FIPS 13001–13321) |
| Features | 8 surface variables (no pressure-level variables yet) |
| Missing values | **none** — 0 NaN, 0 Inf |

| variable | units |
|---|---|
| `2m_temperature` | K |
| `2m_dewpoint_temperature` | K |
| `10m_u_component_of_wind` | m s⁻¹ |
| `10m_v_component_of_wind` | m s⁻¹ |
| `mean_sea_level_pressure` | Pa |
| `total_cloud_cover` | fraction (0–1) |
| `total_column_water_vapour` | kg m⁻² |
| `total_precipitation` | m |

Both per-year and combined files are provided and are **bit-identical** where they overlap.

## Looking at the raw data

```python
import xarray as xr
ds = xr.open_dataset("ER5_data/georgia_county_2020_2022.nc")
print(ds)

# statewide mean daily temperature in Celsius
(ds["2m_temperature"].mean("county").resample(time="1D").mean() - 273.15).plot()
```

To run the EDA notebook, start it **from inside `ER5_data/`** — it resolves paths relative to
the working directory (it also needs `geopandas` and `matplotlib`).

## Four things to know about the data

Detail and evidence in [`ER5_data/DATA_CHECK.md`](ER5_data/DATA_CHECK.md). The shared loader
already handles all four — they matter only if you open the raw files yourself.

1. **Longitude is 0–360**, not −180–180. Subtract 360 before plotting by coordinate or doing a
   spatial join. (The EDA map is fine — it joins on `GEOID`.)
2. **Seven county pairs share an ERA5 grid cell** and have byte-identical series: Early/Miller,
   Chattahoochee/Muscogee, Houston/Peach, Taliaferro/Warren, Banks/Jackson, Elbert/Hart,
   Franklin/Stephens. ERA5 is 0.25° (~28 km) and those counties are smaller than one cell. They
   are not independent observations — keep each pair in the same fold.
3. **12.3% of precipitation values are very slightly negative** (worst: −3.7 × 10⁻⁹ m). Normal
   ERA5 spectral artefact; clip at zero before summing.
4. **Temperatures are in Kelvin** and precipitation in **metres**, as ERA5 ships them.

The data validates well against published climatology: mean annual precipitation 1271 mm against
a NOAA normal of ~1270 mm, and the coldest day in the record (2022-12-24, −6.8 °C) is Winter
Storm Elliott.

---

## Archived: GeoTabShift

[`geotab/`](geotab/) holds the earlier phase — a leakage-controlled, country-held-out benchmark
for tabular foundation models on a global local-government web census. It is complete:
a [24-page report](geotab/paper/GeoTabShift_CRISPDM_Report.pdf), a
[leakage audit](geotab/LEAKAGE_AUDIT.md), 59 result tables and 2,056 per-country predictions.

Kept because the methodology transfers: auditing features for leakage before modelling,
holding out whole geographic domains rather than random rows, and treating the domain rather
than the row as the unit of statistical analysis. If the weather project ends up predicting
anything county-by-county, those are the same problems.
