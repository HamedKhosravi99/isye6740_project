# ISYE 6740 — Project repository

**Current project: ERA5 hourly weather for all 159 Georgia counties, 2020–2022.**

Earlier work on tabular foundation models (GeoTabShift) is complete and archived in
[`geotab/`](geotab/) — nothing was deleted.

---

## ⚠️ `git-lfs` is required

The `.nc` data files are LFS-tracked. Without `git-lfs` a clone or pull **fails** and you
end up with the notebooks but no data:

```bash
brew install git-lfs      # or https://git-lfs.com
git lfs install
git lfs pull
```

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
| **Suggested plan** | [`suggested-plan.md`](suggested-plan.md) — CRISP-DM checklist, roles A–E, one blocking step then parallel |
| **Shared loader, splits, spatial data, scorer** | [`SHARED_PACKAGE.md`](SHARED_PACKAGE.md) — Phase 3, done; use it for all data and scoring |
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

## Quick start

```bash
git clone https://github.com/HamedKhosravi99/isye6740_project.git
cd isye6740_project
git lfs pull

pip install -r requirements.txt   # + geopandas matplotlib for the EDA notebook
python -m pytest tests/ -q        # checks the shared package (about a minute)
```

```python
import xarray as xr
ds = xr.open_dataset("ER5_data/georgia_county_2020_2022.nc")
print(ds)

# statewide mean daily temperature in Celsius
(ds["2m_temperature"].mean("county").resample(time="1D").mean() - 273.15).plot()

# for modelling, use the shared loader instead (splits, targets, features — SHARED_PACKAGE.md)
from src.data import load
d = load("train", horizon=6)
```

To run the EDA notebook, start it **from inside `ER5_data/`** — it resolves paths relative to
the working directory.

## Four things to know about the data

Detail and evidence in [`ER5_data/DATA_CHECK.md`](ER5_data/DATA_CHECK.md).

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
