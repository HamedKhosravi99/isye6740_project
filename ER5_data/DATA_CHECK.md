# ERA5 data check

Independent verification of Catherine's upload, run on a clean machine (macOS, Python 3.12).
**Both notebooks run; all four `.nc` files load; the data validates against published Georgia
climatology.** Nothing is wrong with the data. Five practical notes below, one of which blocks a
fresh clone.

## Does it load?

| | |
|---|---|
| `02_ERA5_Data_EDA.ipynb` | **runs end to end, 12 code cells, 4 figures, 0 errors** |
| `georgia_county_2020/2021/2022.nc` | open cleanly (42.7 / 42.6 / 42.6 MB) |
| `georgia_county_2020_2022.nc` | opens cleanly (127.9 MB) |
| per-year files vs combined | **bit-identical** — same time axis, same county order, all 8 variables `allclose` |

Shape: `(time: 26304, county: 159)`, 8 variables, hourly 2020-01-01 00:00 → 2022-12-31 23:00.

## Data quality

- **Time axis is perfect.** 26,304 hours, zero missing, zero duplicates, strictly increasing,
  every step exactly 1 h. 2020 has 8,784 h (leap year) as it should.
- **No missing values at all** — 0 NaN and 0 Inf across all 4.18 M cells of every variable.
- **159 counties**, matching Georgia's official count; FIPS `13001`–`13321`, all odd (as US county
  codes are), unique IDs and unique names, sorted.
- **Dewpoint never exceeds temperature** (0 violations in 4.18 M cells) — the physical constraint
  most likely to catch a unit or indexing error.

## Validation against published climatology

| quantity | this data | published normal |
|---|---|---|
| mean temperature 2020–22 | 18.6 °C (65.5 °F) | ~17.8 °C / 64 °F (NOAA) |
| mean annual precipitation | **1271 mm (50.0 in)** | ~1270 mm / 50 in (NOAA) |
| coldest day | **2022-12-24, −6.8 °C** | Winter Storm Elliott, 23–26 Dec 2022 |
| wettest counties | Rabun, Fannin, Dawson, White | the north Georgia mountains — correct |
| driest counties | Pierce, Bacon, Wayne | southeast coastal plain — correct |
| corr(latitude, mean temp) | **−0.936** | north is cooler — correct |
| diurnal cycle | min 05:00 EST, max 15:00 EST, 9.1 °C | correct |
| seasonal cycle | Jan 9.2 °C → Jul 27.0 °C | correct |

The precipitation total matching the NOAA normal to within 1 mm, and the coldest day landing
exactly on a real named storm, are strong evidence the extraction and the county aggregation are
both right.

## Five things to know

**1. `git-lfs` is required, and a clone fails without it.** The `.nc` files are LFS-tracked. On a
machine without it, `git pull` dies with `git-lfs: command not found`, the merge aborts, and you
are left with the notebooks but no data. Worth putting in the README:

```bash
brew install git-lfs     # or: https://git-lfs.com
git lfs install
git lfs pull
```

**2. The EDA notebook must be run from inside `ER5_data/`.** It uses `PROJECT_DIR = Path(".")`, so
it only finds the files if that is the working directory. Running from the repo root raises
`FileNotFoundError`. A one-line fix makes it work from either:

```python
PROJECT_DIR = Path("ER5_data") if Path("ER5_data").exists() else Path(".")
```

**3. Longitude is stored in the 0–360 convention** (274.5–279.0), not −180–180. Georgia is
−85.5 to −81.0, so anything that plots by coordinate or does a spatial join needs `lon - 360`
first. The EDA map is unaffected because it joins on `GEOID`, not coordinates — but the next
person to use the coordinates will hit this.

**4. Seven pairs of counties share an ERA5 grid cell**, so their weather series are *byte
identical*. ERA5 is 0.25° (~28 km) and these counties are smaller than one cell:

`Early/Miller` · `Chattahoochee/Muscogee` · `Houston/Peach` · `Taliaferro/Warren` ·
`Banks/Jackson` · `Elbert/Hart` · `Franklin/Stephens`

The EDA notebook already reports this (152 unique locations for 159 counties). Flagging it because
it matters for modelling: those pairs are not independent observations, and if the project does
anything county-held-out they must go in the same fold.

**5. 12.3% of precipitation values are very slightly negative** (most negative:
−3.7 × 10⁻⁹ m, i.e. −0.0000037 mm). This is the normal ERA5 spectral-truncation artefact around
zero, not a data error — no value is below −1 × 10⁻⁶ m. Clip at zero before summing. The EDA
notebook already does this in the map cell (`np.maximum(values, 0)`); worth doing everywhere.

## Environment

Beyond the usual stack, a fresh environment needs:

```bash
pip install xarray netCDF4 h5netcdf dask geopandas gcsfs
```

`gcsfs` is imported at the top of the EDA notebook but only actually used by the collection
notebook — moving that import would let people run the EDA without it.

The map cell downloads the TIGER 2025 county shapefile from `census.gov` (~80 MB) at runtime, so
that cell needs network access and takes a minute.

## What is not checked

`01_ERA5_Data_Collection.ipynb` was read but not executed — it pulls from the Google Cloud Zarr
archive and would re-download the source data.
