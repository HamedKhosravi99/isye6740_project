"""Shared spatial package — Phase 3, Drop 2.

Geometry, neighbours, wind-frame features, graphs, the grid and regions for the 159 Georgia
counties. Every county axis follows the data file's order (sorted FIPS; index 0 is 13001,
Appling).

All geometry uses the ERA5 grid points the data were sampled at, not county centroids. Seven
pairs of counties share a grid cell ("twins"): identical coordinates and identical series.

Static artefacts live in data/spatial/ (built by src/build_spatial.py). Anything that varies
with time — upwind neighbours, the wind frame, wind-weighted adjacency — is computed here on
demand, from data at or before the hour asked for.

Time arguments are absolute hour indices into the data file (0 = 2020-01-01 00:00 UTC). The
loader (src/data.py) passes its forecast origins, so most people never call these directly.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NC = ROOT / "ER5_data" / "georgia_county_2020_2022.nc"
SPATIAL = ROOT / "data" / "spatial"

R_EARTH_KM = 6371.0
M_PER_DEG = 111_320.0              # metres per degree of latitude (of longitude at the equator)
GRID_STEP = 0.25                   # ERA5 resolution, degrees
GRID_NORTH, GRID_WEST = 35.0, -85.5  # centre of grid row 0 / column 0
GRID_SHAPE = (18, 19)
CALM_MS = 0.5                      # below this wind speed the direction is treated as undefined


def _readonly(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)        # cached arrays are shared; copy before modifying
    return a


# ------------------------------------------------------------------ geometry

@lru_cache(maxsize=None)
def counties() -> pd.DataFrame:
    """One row per county: county_id, name, lat, lon (−180…180), grid row/col/cell, ERA5
    static fields (elevation_m, orography_std_m, land_sea_mask, lake_cover)."""
    return pd.read_parquet(SPATIAL / "static.parquet")


def coords() -> tuple[np.ndarray, np.ndarray]:
    """Latitude and longitude (−180…180) of each county's grid point, degrees."""
    c = counties()
    return c["lat"].to_numpy(float), c["lon"].to_numpy(float)


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. Broadcasts."""
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((la2 - la1) / 2) ** 2
         + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2)
    return 2 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


@lru_cache(maxsize=None)
def distance_km() -> np.ndarray:
    """[159, 159] great-circle distance between grid points. Twins are at distance 0."""
    lat, lon = coords()
    return _readonly(haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :]))


@lru_cache(maxsize=None)
def cell_of() -> np.ndarray:
    """[159] grid-cell id of each county (row * 19 + col). Twins share an id."""
    return _readonly(counties()["cell"].to_numpy())


@lru_cache(maxsize=None)
def representatives() -> np.ndarray:
    """[152] lowest-index county of each occupied cell — one series per distinct cell."""
    _, first = np.unique(cell_of(), return_index=True)
    return _readonly(np.sort(first))


def twins() -> list[tuple[int, int]]:
    """Index pairs of counties that share a grid cell."""
    cell = cell_of()
    return [(i, j) for i in range(len(cell)) for j in range(i + 1, len(cell)) if cell[i] == cell[j]]


def _unit(lat, lon):
    """Unit vectors on the sphere; chord distance between them is monotone in great-circle
    distance, so a KD-tree on these ranks neighbours exactly like haversine."""
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


# ------------------------------------------------------------------ neighbours

@lru_cache(maxsize=None)
def nearest(k: int = 5) -> np.ndarray:
    """[159, k] indices of the k nearest *distinct cells*, skipping the county's own cell.

    A twin is never its partner's neighbour, and a twin pair in a neighbouring cell counts once
    (as its lower-index county), so the k neighbours always carry k different series. Ordered
    nearest first; exact ties (common on a regular grid) go to the lower county index.
    """
    reps = representatives()
    cell = cell_of()
    d = np.round(distance_km()[:, reps], 6)
    d[cell[:, None] == cell[reps][None, :]] = np.inf
    order = np.argsort(d, axis=1, kind="stable")[:, :k]
    return _readonly(reps[order].astype(np.int64))


@lru_cache(maxsize=None)
def winds() -> tuple[np.ndarray, np.ndarray]:
    """10 m wind, u (eastward) and v (northward), m/s, [T, 159] float32 each."""
    import xarray as xr
    with xr.open_dataset(NC) as ds:
        u = ds["10m_u_component_of_wind"].values.astype(np.float32)
        v = ds["10m_v_component_of_wind"].values.astype(np.float32)
    return _readonly(u), _readonly(v)


def trailing_mean(x: np.ndarray, hours: int) -> np.ndarray:
    """Mean over [t − hours + 1, t] along axis 0 — the present and the past only.
    The first hours − 1 steps average whatever is available."""
    x = np.asarray(x, dtype=np.float64)
    c = np.concatenate([np.zeros_like(x[:1]), np.cumsum(x, axis=0)])
    t = np.arange(x.shape[0])
    lo = np.maximum(t + 1 - hours, 0)
    n = (t + 1 - lo).reshape((-1,) + (1,) * (x.ndim - 1))
    return ((c[t + 1] - c[lo]) / n).astype(np.float32)


@lru_cache(maxsize=4)
def upwind(tau: int = 6, k: int = 5, wind: str = "local",
           outside_km: float = 25.0) -> tuple[np.ndarray, np.ndarray]:
    """Upwind-k neighbours for every hour: idx [T, 159, k] int16 and outside [T, 159] bool.

    The wind is the county's own 10 m wind averaged over [t − tau + 1, t] (wind="state": the
    statewide mean wind), so nothing after hour t is used. The upstream point is where the air
    now over the county was tau hours ago: position − tau · 3600 · (ū, v̄) metres, with
    Δlat = Δy / 111 320 and Δlon = Δx / (111 320 · cos φ). Its k nearest distinct cells,
    skipping the county's own cell, are the upwind neighbours, nearest first. If the upstream
    point is more than outside_km from every occupied cell it lies outside Georgia: fall back
    to nearest(k) and flag it in `outside`.

    Takes a few seconds for all 26 304 hours; cached for the session.
    """
    from scipy.spatial import cKDTree

    u, v = winds()
    ub, vb = trailing_mean(u, tau), trailing_mean(v, tau)
    if wind == "state":
        ub = np.repeat(ub.mean(1, keepdims=True), ub.shape[1], axis=1)
        vb = np.repeat(vb.mean(1, keepdims=True), vb.shape[1], axis=1)
    elif wind != "local":
        raise ValueError(f"wind must be 'local' or 'state', not {wind!r}")

    lat, lon = coords()
    up_lat = lat[None, :] - tau * 3600.0 * vb / M_PER_DEG
    up_lon = lon[None, :] - tau * 3600.0 * ub / (M_PER_DEG * np.cos(np.radians(lat)))[None, :]

    reps = representatives()
    cell = cell_of()
    rep_cell = cell[reps]
    tree = cKDTree(_unit(lat[reps], lon[reps]))
    fallback = nearest(k)
    n_time, n_cty = ub.shape
    m = k + 4                      # spare candidates: the own cell is skipped
    idx = np.empty((n_time, n_cty, k), np.int16)
    outside = np.empty((n_time, n_cty), bool)
    for s in range(0, n_time, 2048):
        e = min(s + 2048, n_time)
        chord, j = tree.query(_unit(up_lat[s:e], up_lon[s:e]).reshape(-1, 3), k=m)
        km = (2 * R_EARTH_KM * np.arcsin(np.clip(chord / 2, 0, 1))).reshape(e - s, n_cty, m)
        j = j.reshape(e - s, n_cty, m)
        out = km[..., 0] > outside_km
        key = np.where(rep_cell[j] == cell[None, :, None], np.inf, np.round(km, 6))
        order = np.lexsort((reps[j], key), axis=-1)[..., :k]
        chosen = reps[np.take_along_axis(j, order, axis=-1)]
        idx[s:e] = np.where(out[..., None], fallback[None], chosen)
        outside[s:e] = out
    return _readonly(idx), _readonly(outside)


# ------------------------------------------------------------------ wind frame (N1)

@lru_cache(maxsize=None)
def offsets_km() -> tuple[np.ndarray, np.ndarray]:
    """[159, 159] east and north offset of county j from county i, km, in a tangent plane at
    i. (Within Georgia this matches distance_km() to within about 1 %.)"""
    lat, lon = coords()
    la, lo = np.radians(lat), np.radians(lon)
    east = R_EARTH_KM * (lo[None, :] - lo[:, None]) * np.cos(la)[:, None]
    north = R_EARTH_KM * (la[None, :] - la[:, None])
    return _readonly(east), _readonly(north)


def unit_wind(t_idx, calm_ms: float = CALM_MS) -> tuple[np.ndarray, np.ndarray]:
    """Unit vector of each county's 10 m wind at hour(s) t_idx, [..., 159]; zero when calm."""
    u, v = winds()
    ui, vi = u[t_idx], v[t_idx]
    speed = np.hypot(ui, vi)
    scale = np.where(speed >= calm_ms, 1.0 / np.maximum(speed, 1e-6), 0.0)
    return ui * scale, vi * scale


def wind_frame(t_idx) -> np.ndarray:
    """Along- and cross-wind offset of every county j from county i, in i's wind at hour t.

    Returns [..., 159, 159, 2] float32, km:
        [..., i, j, 0]  along — > 0 means j is downwind of i, < 0 upwind
        [..., i, j, 1]  cross — > 0 means j is to the left of the wind direction
    Calm winds (< 0.5 m/s) have no direction and give 0. Total distance is distance_km(); wind
    speed is in the loader's inputs. t_idx: an int or an array of absolute hour indices.
    Computed per batch from two static offset matrices, so the full
    26 304 × 159 × 159 × 2 tensor (5 GB) is never built.
    """
    east, north = offsets_km()
    wx, wy = unit_wind(np.asarray(t_idx))
    along = east * wx[..., :, None] + north * wy[..., :, None]
    cross = wx[..., :, None] * north - wy[..., :, None] * east
    return np.stack([along, cross], axis=-1).astype(np.float32)


def wind_adjacency(t_idx, sigma_km: float = 50.0, cutoff_km: float = 100.0,
                   normalize: bool = True) -> np.ndarray:
    """The shared upwind kernel, [..., 159, 159] float32: A[i, j] > 0 when j lies upwind of i.

    W[i, j] = max(0, cos θ_ij) · exp(−(d_ij / σ)²) for 0 < d_ij ≤ cutoff, else 0, where θ_ij
    is the angle between "from i towards j" and "upwind" in i's wind at hour t (tangent-plane
    offsets, so |cos θ| ≤ 1). normalize=True (the default, and the shared definition) returns
    A = rownorm(W + I): every row sums to 1 and keeps its self-loop, so calm hours or nothing
    upwind within the cutoff (about 2 % of rows) still give a valid row.

    Person D propagates with A; Person C's fixed-kernel WCA ablation uses log A as a frozen
    attention bias — softmax(log A) = A exactly — so the two use the same kernel.
    """
    d = distance_km()
    east, north = offsets_km()
    planar = np.hypot(east, north)
    along = wind_frame(t_idx)[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_up = np.where(planar > 0, -along / planar, 0.0)
    keep = (d > 0) & (d <= cutoff_km)
    w = np.clip(cos_up, 0.0, 1.0) * np.exp(-(d / sigma_km) ** 2) * keep
    if normalize:
        w = w + np.eye(w.shape[-1])
        w = w / w.sum(-1, keepdims=True)
    return w.astype(np.float32)


# ------------------------------------------------------------------ static graphs

def adjacency_distance(sigma_km: float = 50.0, cutoff_km: float = 100.0) -> np.ndarray:
    """[159, 159] Gaussian distance weights exp(−(d/σ)²), zero beyond the cutoff and on the
    diagonal. Twins (d = 0) get weight 1. Saved as data/spatial/adjacency_distance.npy."""
    d = distance_km()
    w = np.exp(-(d / sigma_km) ** 2) * (d <= cutoff_km)
    np.fill_diagonal(w, 0.0)
    return w.astype(np.float32)


@lru_cache(maxsize=None)
def contiguity() -> np.ndarray:
    """[159, 159] 0/1, symmetric: counties sharing a boundary (US Census county adjacency
    2025, Georgia–Georgia pairs). For CAR/BYM models and as an alternative graph."""
    return _readonly(np.load(SPATIAL / "adjacency_contiguity.npy"))


def normalize_adjacency(w, self_loops: bool = True, mode: str = "sym") -> np.ndarray:
    """GCN normalisation over the last two axes.
    mode="sym": D^-1/2 (W + I) D^-1/2, for undirected graphs;
    mode="row": rows sum to 1, for directed graphs such as wind_adjacency()."""
    w = np.asarray(w, dtype=np.float32)
    if self_loops:
        w = w + np.eye(w.shape[-1], dtype=np.float32)
    deg = w.sum(-1)
    if mode == "sym":
        inv = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0).astype(np.float32)
        return inv[..., :, None] * w * inv[..., None, :]
    if mode == "row":
        return w / np.where(deg > 0, deg, 1.0)[..., :, None]
    raise ValueError(f"mode must be 'sym' or 'row', not {mode!r}")


# ------------------------------------------------------------------ grid (Person E)

def grid_index() -> np.ndarray:
    """[159, 2] (row, col) of each county on the 18 × 19 grid: row 0 = 35.00°N (north),
    col 0 = 85.50°W (west)."""
    return counties()[["row", "col"]].to_numpy()


def grid_mask() -> np.ndarray:
    """[18, 19] bool, True where a county's grid point is (152 of 342 cells)."""
    m = np.zeros(GRID_SHAPE, bool)
    r, c = grid_index().T
    m[r, c] = True
    return m


def to_grid(x, fill=0.0):
    """[..., 159] → [..., 18, 19]. Empty cells get `fill` — mask them out of any loss with
    grid_mask(). Twins write the same cell; their inputs are identical, so nothing is lost."""
    x = np.asarray(x)
    out = np.full(x.shape[:-1] + GRID_SHAPE, fill, dtype=np.result_type(x.dtype, type(fill)))
    r, c = grid_index().T
    out[..., r, c] = x
    return out


def from_grid(g):
    """[..., 18, 19] → [..., 159]. Twins read the same cell, so they get the same value."""
    r, c = grid_index().T
    return np.asarray(g)[..., r, c]


# ------------------------------------------------------------------ regions

@lru_cache(maxsize=None)
def regions() -> dict:
    """NOAA's nine Georgia climate divisions — the fallback regions for Persons D and E.

    Returns division [159] (0–8), names [9], membership [159, 9] one-hot,
    adjacency [9, 9] (two divisions touch if any of their counties are contiguous) and
    centroid [9, 2] (mean lat, lon of member grid points).
    """
    spec = json.loads((SPATIAL / "regions_noaa.json").read_text())
    ids = counties()["county_id"].tolist()
    division = np.array([spec["division_of"][c] - 1 for c in ids])
    n = len(spec["names"])
    membership = np.eye(n, dtype=np.float32)[division]
    lat, lon = coords()
    centroid = np.array([[lat[division == r].mean(), lon[division == r].mean()] for r in range(n)])
    return {"division": division, "names": list(spec["names"]), "membership": membership,
            "adjacency": np.array(spec["adjacency"], dtype=np.int8), "centroid": centroid}


# ------------------------------------------------------------------ spatial folds (RQ4)

@lru_cache(maxsize=None)
def folds() -> dict:
    """Five contiguous latitude bands with a 50 km buffer.

    Returns {"fold_of": [159] int, "n_folds": 5, "buffer_km": 50.0,
             k: {"test": idx, "buffer": idx, "train": idx} for k in 0..4}.
    Fold 0 is the northernmost band. Twins are always in the same fold.
    """
    spec = json.loads((SPATIAL / "folds.json").read_text())
    ids = counties()["county_id"].tolist()
    pos = {c: i for i, c in enumerate(ids)}
    out = {"fold_of": np.array([spec["fold_of"][c] for c in ids]),
           "n_folds": spec["n_folds"], "buffer_km": spec["buffer_km"]}
    for k in range(spec["n_folds"]):
        out[k] = {part: np.array(sorted(pos[c] for c in spec["folds"][str(k)][part]), dtype=int)
                  for part in ("test", "buffer", "train")}
    return out


@lru_cache(maxsize=None)
def cold_start_spec() -> dict:
    """The cold-start protocol for N2 (data/spatial/cold_start.json); use data.cold_start()."""
    return json.loads((SPATIAL / "cold_start.json").read_text())
