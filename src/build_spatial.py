"""Build the committed spatial artefacts in data/spatial/ — Phase 3, Drop 2.

    python src/build_spatial.py

Public inputs, downloaded once into data/external/ (git-ignored):
  * ERA5 static fields (surface geopotential, orography std, land-sea mask, lake cover) from the
    WeatherBench-2 Zarr archive the county data were extracted from — same grid, same cells
  * US Census county adjacency file, 2025
  * NOAA NCEI county-to-climate-division table

Outputs (small, committed): static.parquet, nbr_idx.npy, adjacency_distance.npy,
adjacency_contiguity.npy, grid_index.npy, grid_mask.npy, regions_noaa.json, folds.json,
cold_start.json and a README with provenance and checksums. Deterministic: rerunning it gives
byte-identical .npy and .json files.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import sys
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NC = ROOT / "ER5_data" / "georgia_county_2020_2022.nc"
OUT = ROOT / "data" / "spatial"
EXT = ROOT / "data" / "external"

ZARR = "weatherbench2/datasets/era5/1959-2023_01_10-full_37-1h-0p25deg-chunk-1.zarr"
STATIC_VARS = ["geopotential_at_surface", "standard_deviation_of_orography",
               "land_sea_mask", "lake_cover"]
URLS = {
    "county_adjacency2025.txt":
        "https://www2.census.gov/geo/docs/reference/county_adjacency/county_adjacency2025.txt",
    "county-to-climdivs.txt":
        "https://www.ncei.noaa.gov/monitoring-content/data/us/climdiv/monthly/current/county-to-climdivs.txt",
}
G = 9.80665                       # m s⁻², geopotential → height
N_FOLDS, BUFFER_KM = 5, 50.0
COLD_K = [24, 72, 168]
NOAA_GA_NAMES = ["Northwest", "North Central", "Northeast", "West Central", "Central",
                 "East Central", "Southwest", "South Central", "Southeast"]   # divisions 0901–0909


def fetch(name: str) -> Path:
    path = EXT / name
    if not path.exists():
        EXT.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {URLS[name]}")
        urllib.request.urlretrieve(URLS[name], path)
    return path


def era5_static(lat, lon) -> pd.DataFrame:
    path = EXT / "era5_static_georgia_box.nc"
    if not path.exists():
        import gcsfs
        EXT.mkdir(parents=True, exist_ok=True)
        print(f"  downloading ERA5 static fields from gs://{ZARR}")
        z = xr.open_zarr(gcsfs.GCSFileSystem(token="anon").get_mapper(ZARR))
        box = z[STATIC_VARS].sel(latitude=slice(36.0, 30.0), longitude=slice(273.5, 280.0)).load()
        box.attrs.update(source=f"gs://{ZARR} (static fields)", retrieved=str(date.today()))
        box.to_netcdf(path)
    box = xr.open_dataset(path)
    pts = box.sel(latitude=xr.DataArray(lat, dims="county"),
                  longitude=xr.DataArray(lon % 360, dims="county"))
    assert np.allclose(pts.latitude, lat) and np.allclose(pts.longitude, lon % 360), "grid mismatch"
    return pd.DataFrame({
        "elevation_m": pts["geopotential_at_surface"].values / G,
        "orography_std_m": pts["standard_deviation_of_orography"].values,
        "land_sea_mask": pts["land_sea_mask"].values,
        "lake_cover": pts["lake_cover"].values,
    })


def balanced_bands(row: np.ndarray, n_bands: int) -> np.ndarray:
    """Split whole grid rows (north → south) into n contiguous bands with county counts as
    equal as possible. Returns the band of each county."""
    rows = np.arange(row.max() + 1)
    count = np.bincount(row, minlength=len(rows))
    target = count.sum() / n_bands
    best, best_cost = None, np.inf
    for cuts in itertools.combinations(range(1, len(rows)), n_bands - 1):
        sizes = np.add.reduceat(count, (0,) + cuts)
        cost = ((sizes - target) ** 2).sum()
        if cost < best_cost:
            best, best_cost = cuts, cost
    band_of_row = np.searchsorted(np.array(best), rows, side="right")
    return band_of_row[row]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ds = xr.open_dataset(NC)
    ids = [str(x) for x in ds.county_id.values]
    names = [str(x) for x in ds.county_name.values]
    lat = ds.latitude.values.astype(float)
    lon = ds.longitude.values.astype(float) - 360.0
    assert ids == sorted(ids) and len(ids) == 159

    # ---------------------------------------------------------- static.parquet
    import src.spatial as sp
    row = np.rint((sp.GRID_NORTH - lat) / sp.GRID_STEP).astype(int)
    col = np.rint((lon - sp.GRID_WEST) / sp.GRID_STEP).astype(int)
    assert row.min() == 0 and row.max() == sp.GRID_SHAPE[0] - 1
    assert col.min() == 0 and col.max() == sp.GRID_SHAPE[1] - 1
    static = pd.DataFrame({"county_id": ids, "name": names, "lat": lat, "lon": lon,
                           "row": row, "col": col, "cell": row * sp.GRID_SHAPE[1] + col})
    static = pd.concat([static, era5_static(lat, lon)], axis=1)
    static.to_parquet(OUT / "static.parquet", index=False)
    print(f"static.parquet: {len(static)} counties, {static['cell'].nunique()} cells, "
          f"elevation {static['elevation_m'].min():.0f}–{static['elevation_m'].max():.0f} m")

    # ---------------------------------------------------------- graphs and grid
    np.save(OUT / "nbr_idx.npy", np.asarray(sp.nearest(5)))
    np.save(OUT / "adjacency_distance.npy", sp.adjacency_distance())
    np.save(OUT / "grid_index.npy", sp.grid_index().astype(np.int64))
    np.save(OUT / "grid_mask.npy", sp.grid_mask())

    pos = {c: i for i, c in enumerate(ids)}
    adj = pd.read_csv(fetch("county_adjacency2025.txt"), sep="|", dtype=str)
    adj = adj[adj["County GEOID"].isin(pos) & adj["Neighbor GEOID"].isin(pos)
              & (adj["County GEOID"] != adj["Neighbor GEOID"])]
    contig = np.zeros((159, 159), np.int8)
    contig[adj["County GEOID"].map(pos), adj["Neighbor GEOID"].map(pos)] = 1
    assert (contig == contig.T).all()
    np.save(OUT / "adjacency_contiguity.npy", contig)
    print(f"contiguity: {int(contig.sum() // 2)} borders, degree {contig.sum(1).min()}–{contig.sum(1).max()}")

    # ---------------------------------------------------------- NOAA regions
    cd = pd.read_csv(fetch("county-to-climdivs.txt"), sep=r"\s+", skiprows=3, dtype=str)
    cd = cd[cd["POSTAL_FIPS_ID"].isin(pos)]
    division_of = {c: int(d[2:]) for c, d in zip(cd["POSTAL_FIPS_ID"], cd["CLIMDIV_ID"])}
    assert set(division_of) == set(ids) and set(division_of.values()) == set(range(1, 10))
    div = np.array([division_of[c] - 1 for c in ids])
    reg_adj = np.zeros((9, 9), np.int8)
    a, b = np.nonzero(contig)
    reg_adj[div[a], div[b]] = 1
    np.fill_diagonal(reg_adj, 0)
    (OUT / "regions_noaa.json").write_text(json.dumps({
        "source": URLS["county-to-climdivs.txt"],
        "note": "NOAA matches each county to the climate division containing its centroid. "
                "Division d (1-9) is NCEI division 09d; names follow NCEI.",
        "names": NOAA_GA_NAMES,
        "division_of": division_of,
        "adjacency": reg_adj.tolist(),
    }, indent=1))
    print("regions: " + ", ".join(f"{n} {int((div == r).sum())}" for r, n in enumerate(NOAA_GA_NAMES)))

    # ---------------------------------------------------------- spatial folds
    band = balanced_bands(row, N_FOLDS)
    d = sp.haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    folds = {}
    for k in range(N_FOLDS):
        test = band == k
        buffer = ~test & (d[:, test] <= BUFFER_KM).any(1)
        train = ~test & ~buffer
        folds[str(k)] = {part: [ids[i] for i in np.nonzero(m)[0]]
                         for part, m in (("test", test), ("buffer", buffer), ("train", train))}
    (OUT / "folds.json").write_text(json.dumps({
        "n_folds": N_FOLDS, "buffer_km": BUFFER_KM,
        "rule": "contiguous latitude bands built from whole ERA5 grid rows (fold 0 = north), "
                "balanced by county count; twins share a row so they share a fold; for fold k, "
                "counties within buffer_km of a test county are excluded from training",
        "fold_of": {c: int(band[i]) for i, c in enumerate(ids)},
        "folds": folds,
    }, indent=1))
    print("folds (test/buffer/train): " + "; ".join(
        f"{k}: {len(f['test'])}/{len(f['buffer'])}/{len(f['train'])}" for k, f in folds.items()))

    # ---------------------------------------------------------- cold-start protocol
    episodes = [{"eval_start": f"2022-{m:02d}-08T00:00", "eval_end": f"2022-{m:02d}-22T00:00"}
                for m in range(1, 13)]
    (OUT / "cold_start.json").write_text(json.dumps({
        "K_hours": COLD_K, "stride": 6, "episodes": episodes,
        "rule": "For each episode, evaluation origins are [eval_start, eval_end) at the given "
                "stride. The K-hour history is the K hours immediately before eval_start, so "
                "every K is scored on the same rows. Labelled history examples for horizon H "
                "are origins in [eval_start - K, eval_start - H]: their targets end by "
                "eval_start. A county is new when its spatial fold is held out; models are "
                "trained on that fold's training counties.",
    }, indent=1))

    # ---------------------------------------------------------- README
    files = sorted(p for p in OUT.iterdir() if p.suffix in {".npy", ".json", ".parquet"})
    lines = [
        "# data/spatial — shared spatial artefacts (Phase 3, Drop 2)",
        "",
        "Built by `python src/build_spatial.py`; read through `src/spatial.py`. All arrays use the",
        "county order of `ER5_data/georgia_county_2020_2022.nc` (sorted FIPS). Geometry is on the",
        "ERA5 grid points the data were sampled at; the seven twin pairs share a cell.",
        "",
        "| file | shape | what |",
        "|---|---|---|",
        "| `static.parquet` | 159 rows | county_id, name, lat, lon, grid row/col/cell, ERA5 elevation_m (surface geopotential ÷ 9.80665), orography_std_m, land_sea_mask, lake_cover |",
        "| `nbr_idx.npy` | [159, 5] | nearest 5 distinct cells, own cell skipped |",
        "| `adjacency_distance.npy` | [159, 159] | exp(−(d/50 km)²), zero beyond 100 km and on the diagonal |",
        "| `adjacency_contiguity.npy` | [159, 159] | 1 if the counties share a boundary |",
        "| `grid_index.npy` | [159, 2] | (row, col) on the 18 × 19 grid; row 0 = 35.00°N, col 0 = 85.50°W |",
        "| `grid_mask.npy` | [18, 19] | occupied cells (152) |",
        "| `regions_noaa.json` | 9 regions | NOAA climate division of each county, names, region adjacency |",
        "| `folds.json` | 5 folds | latitude bands, 50 km buffer, test/buffer/train counties per fold |",
        "| `cold_start.json` | 12 episodes | the N2 cold-start protocol |",
        "",
        "Not stored: upwind neighbours, the wind frame and wind-weighted adjacency vary every hour",
        "and are computed by `src/spatial.py` in seconds.",
        "",
        "## Sources",
        "",
        f"- ERA5 static fields: `gs://{ZARR}`",
        f"- Census county adjacency 2025: {URLS['county_adjacency2025.txt']}",
        f"- NOAA NCEI county → climate division: {URLS['county-to-climdivs.txt']}",
        "",
        "## Checksums (sha256, first 16 hex)",
        "",
        "| file | sha256 |",
        "|---|---|",
    ] + [f"| `{p.name}` | `{sha256(p)}` |" for p in files]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(files)} artefacts + README to {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
