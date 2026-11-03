# data/spatial — shared spatial artefacts (Phase 3, Drop 2)

Built by `python src/build_spatial.py`; read through `src/spatial.py`. All arrays use the
county order of `ER5_data/georgia_county_2020_2022.nc` (sorted FIPS). Geometry is on the
ERA5 grid points the data were sampled at; the seven twin pairs share a cell.

| file | shape | what |
|---|---|---|
| `static.parquet` | 159 rows | county_id, name, lat, lon, grid row/col/cell, ERA5 elevation_m (surface geopotential ÷ 9.80665), orography_std_m, land_sea_mask, lake_cover |
| `nbr_idx.npy` | [159, 5] | nearest 5 distinct cells, own cell skipped |
| `adjacency_distance.npy` | [159, 159] | exp(−(d/50 km)²), zero beyond 100 km and on the diagonal |
| `adjacency_contiguity.npy` | [159, 159] | 1 if the counties share a boundary |
| `grid_index.npy` | [159, 2] | (row, col) on the 18 × 19 grid; row 0 = 35.00°N, col 0 = 85.50°W |
| `grid_mask.npy` | [18, 19] | occupied cells (152) |
| `regions_noaa.json` | 9 regions | NOAA climate division of each county, names, region adjacency |
| `folds.json` | 5 folds | latitude bands, 50 km buffer, test/buffer/train counties per fold |
| `cold_start.json` | 12 episodes | the N2 cold-start protocol |

Not stored: upwind neighbours, the wind frame and wind-weighted adjacency vary every hour
and are computed by `src/spatial.py` in seconds.

## Sources

- ERA5 static fields: `gs://weatherbench2/datasets/era5/1959-2023_01_10-full_37-1h-0p25deg-chunk-1.zarr`
- Census county adjacency 2025: https://www2.census.gov/geo/docs/reference/county_adjacency/county_adjacency2025.txt
- NOAA NCEI county → climate division: https://www.ncei.noaa.gov/monitoring-content/data/us/climdiv/monthly/current/county-to-climdivs.txt

## Checksums (sha256, first 16 hex)

| file | sha256 |
|---|---|
| `adjacency_contiguity.npy` | `990e6e43faf59df5` |
| `adjacency_distance.npy` | `ac26263d50445a43` |
| `cold_start.json` | `70418e3dd3586edc` |
| `folds.json` | `b14e87ed078ad7ae` |
| `grid_index.npy` | `d3240f168dce95cc` |
| `grid_mask.npy` | `8ad9d613afeba796` |
| `nbr_idx.npy` | `3a1bcea96e81006a` |
| `regions_noaa.json` | `907c15a71334a070` |
| `static.parquet` | `b1e0ae99eeb594ba` |
