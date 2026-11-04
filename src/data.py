"""Shared loader — Phase 3, Drop 1.

One loader for every model, so everyone trains and evaluates on identical data:

    from src.data import load, tabular
    d = load("train", horizon=6)
    d["x_seq"][i]            # [159, 72, 8]   72 h of history ending at origin i
    d["x_seq"][batch]        # [B, 159, 72, 8]
    d["y_total"]             # [n, 159]       mm over (t, t+6]
    d["y_occ"]               # [n, 159]       y_total > 6/6 mm

    t = tabular("train", horizon=6, nbr="nearest")    # for trees: named columns, one row per
    t["X"], t["y_total"], t["y_occ"], t["keys"]        # (origin, county)

Conventions (checked in tests/test_shared.py):
  * total_precipitation[t] is the rain in the hour ENDING at time[t], so it is known at origin
    t; the H-hour target is the rain over (t, t + H] = hours t+1 … t+H.
  * Splits — train: 2020–21 minus validation weeks and embargo; val: 13 weeks spread over 2021
    (every 4th 7-day block); test: 2022. No hour of data appears in both a training sample
    (its 72 h of input plus 24 h of target) and a validation or test sample.
  * Every split uses the same origins for every horizon.
  * Subsampled origins (stride s, test_common) rotate through the hours of the day, so every
    UTC hour — including ERA5's 06/18 UTC forecast seam — is represented equally.
  * Scalers and climatology are fitted on the train split only (with fold=k: on that fold's
    training counties only).
  * Occurrence threshold for horizon H is H / 6 mm (1 mm in 6 h).
  * Precipitation inputs are always log1p(mm); standardize=True then z-scores every channel.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from numpy.lib.stride_tricks import sliding_window_view

from src import spatial

ROOT = Path(__file__).resolve().parents[1]
NC = ROOT / "ER5_data" / "georgia_county_2020_2022.nc"

# channel: file variable. Units after loading: tp mm (clipped at 0), t2m/d2m °C, u10/v10 m/s,
# msl hPa, tcc 0–1, tcwv kg m⁻². As inputs, tp is log1p(mm).
VARS = {"tp": "total_precipitation", "t2m": "2m_temperature",
        "d2m": "2m_dewpoint_temperature", "u10": "10m_u_component_of_wind",
        "v10": "10m_v_component_of_wind", "msl": "mean_sea_level_pressure",
        "tcc": "total_cloud_cover", "tcwv": "total_column_water_vapour"}
CHANNELS = list(VARS)
WINDOW = 72                # hours of input, including the origin hour
MAX_H = 24                 # longest horizon; every split keeps origins valid for it
HORIZONS = (1, 3, 6, 12, 24)
EMBARGO = WINDOW + MAX_H   # 96 h: the length of one sample window
TEST_YEAR, VAL_YEAR = 2022, 2021
VAL_EVERY, VAL_FIRST = 4, 1          # validation = 7-day blocks 1, 5, 9, …, 49 of 2021
COMMON_STRIDE = 6                    # test_common: 4 origins a day, rotating through the hours
PHYSICAL = ["lat", "lon", "elevation_m", "orography_std_m", "land_sea_mask", "lake_cover"]
CLIMATOLOGY = ["clim_mm_per_day", "clim_wet_frac"]

OWN_TP_LAGS = (0, 1, 2, 3, 6, 12, 24)
OTHER_LAGS = (0, 3, 6, 24)
NBR_TP_LAGS = (0, 1, 3, 6)
TIME_NAMES = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]

_TEST_NOTICE: set[str] = set()


def threshold_mm(horizon: int) -> float:
    """Occurrence threshold for a horizon: H / 6 mm, so 1 mm in 6 h."""
    return horizon / 6.0


def _readonly(a):
    a.setflags(write=False)        # cached arrays are shared; copy before modifying
    return a


# ------------------------------------------------------------------ raw data

@lru_cache(maxsize=None)
def raw() -> dict:
    """Physical-unit arrays [T, 159] float32 per channel, plus `time` and `county_id`."""
    with xr.open_dataset(NC) as ds:
        time = pd.DatetimeIndex(ds.time.values)
        county_id = ds.county_id.values.astype(str)
        out = {}
        for ch, var in VARS.items():
            x = ds[var].values.astype(np.float64)
            if ch == "tp":
                x = np.clip(x, 0.0, None) * 1000.0      # m → mm; ERA5 has tiny negatives
            elif ch in ("t2m", "d2m"):
                x = x - 273.15                           # K → °C
            elif ch == "msl":
                x = x / 100.0                            # Pa → hPa
            out[ch] = _readonly(x.astype(np.float32))
    assert (np.diff(time.asi8) == 3_600_000_000_000).all(), "time axis is not hourly"
    assert time[0] == pd.Timestamp("2020-01-01 00:00"), "hour index assumes a midnight start"
    assert list(county_id) == list(spatial.counties()["county_id"]), "county order mismatch"
    return {"time": time, "county_id": county_id, **out}


# ------------------------------------------------------------------ splits

def rotating(origin_idx: np.ndarray, stride: int) -> np.ndarray:
    """Mask keeping `24 / stride` origins per day, shifted by one hour each day, so every UTC
    hour is equally represented over `stride` days. (A fixed 00/06/12/18 subset would put half
    the origins on ERA5's 06/18 UTC forecast seam, where persistence is much weaker.)"""
    o = np.asarray(origin_idx)
    return (o % 24 - o // 24) % stride == 0


@lru_cache(maxsize=None)
def split_origins() -> dict:
    """Origin hour indices for train, val and test."""
    time = raw()["time"]
    t = np.arange(len(time))
    valid = (t >= WINDOW - 1) & (t <= len(time) - 1 - MAX_H)
    year = time.year.to_numpy()
    test = valid & (year == TEST_YEAR)
    block = (t - time.get_loc(pd.Timestamp(f"{VAL_YEAR}-01-01"))) // 168
    val = valid & (year == VAL_YEAR) & (block % VAL_EVERY == VAL_FIRST)
    # embargo: a train origin within EMBARGO − 1 h of a val/test origin would share hours
    near = np.convolve((val | test).astype(int), np.ones(2 * EMBARGO - 1, int), mode="same") > 0
    train = valid & (year < TEST_YEAR) & ~near
    return {name: _readonly(t[m]) for name, m in (("train", train), ("val", val), ("test", test))}


def origins(split: str, stride: int = 1) -> np.ndarray:
    """Origin hour indices of a split.

    train / val / test; test_common and spatial = test with stride 6; cold24 / cold72 /
    cold168 = the cold-start evaluation origins (test episodes). stride s keeps 24/s origins
    a day, rotating through the hours (see rotating()).
    """
    if split in ("test_common", "spatial"):
        split, stride = "test", COMMON_STRIDE
    if split.startswith("cold"):
        return cold_start(int(split[4:]))["eval"]
    if split not in ("train", "val", "test"):
        raise ValueError(f"unknown split {split!r}")
    o = split_origins()[split]
    return o[rotating(o, stride)] if stride > 1 else o


def _resolve(split: str, stride: int, origin_idx) -> np.ndarray:
    """The split's origins, or explicit origin indices (e.g. a cold-start history) checked to
    have a full 72 h input window and 24 h of targets inside the data."""
    if origin_idx is None:
        return origins(split, stride)
    o = np.asarray(origin_idx, dtype=np.int64)
    if o.size and (o.min() < WINDOW - 1 or o.max() > len(raw()["time"]) - 1 - MAX_H):
        raise ValueError("origin_idx outside the valid range")
    return o


def _notice(split: str):
    if split.startswith(("test", "spatial", "cold")) and split not in _TEST_NOTICE:
        _TEST_NOTICE.add(split)
        print(f"[src.data] {split}: 2022 test data — run it once, after your model is final.")


# ------------------------------------------------------------------ targets

def targets(origin_idx: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-hour increments [n, 159, H] (mm), totals [n, 159] and occurrence [n, 159] for
    forecasts issued at origin_idx: rain in hours t+1 … t+H."""
    if not 1 <= horizon <= MAX_H:
        raise ValueError(f"horizon must be 1–{MAX_H}")
    tp = raw()["tp"]
    o = np.asarray(origin_idx)
    inc = tp[o[:, None] + 1 + np.arange(horizon)[None, :]]          # [n, H, 159]
    inc = np.ascontiguousarray(np.transpose(inc, (0, 2, 1)))         # [n, 159, H]
    total = inc.sum(-1, dtype=np.float64)
    return inc, total.astype(np.float32), total > threshold_mm(horizon)


def history_targets(origin_idx: np.ndarray, cutoff: int, horizon: int = MAX_H) -> np.ndarray:
    """Per-hour increments [n, 159, horizon] with every hour after `cutoff` set to NaN — the
    labels a cold-start model may see when its history ends at hour `cutoff`. Mask NaNs out of
    the loss."""
    inc, _, _ = targets(origin_idx, horizon)
    hour = np.asarray(origin_idx)[:, None, None] + 1 + np.arange(horizon)[None, None, :]
    return np.where(hour <= cutoff, inc, np.nan).astype(np.float32)


# ------------------------------------------------------------------ inputs

def _fit_counties(fold: int | None) -> np.ndarray:
    """Counties whose train-split data may be used for fitted statistics."""
    return np.arange(len(raw()["county_id"])) if fold is None else spatial.folds()[fold]["train"]


@lru_cache(maxsize=None)
def scalers(fold: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std over the train split's origin hours, counties pooled (with
    fold=k: that fold's training counties only); tp on the log1p scale."""
    tr = split_origins()["train"]
    cty = _fit_counties(fold)
    r = raw()
    mu, sd = [], []
    for ch in CHANNELS:
        x = r[ch][tr][:, cty]
        x = np.log1p(x) if ch == "tp" else x
        mu.append(x.mean(dtype=np.float64))
        sd.append(x.std(dtype=np.float64))
    return _readonly(np.array(mu, np.float32)), _readonly(np.array(sd, np.float32))


@lru_cache(maxsize=2)
def features(standardize: bool = True, fold: int | None = None) -> np.ndarray:
    """[T, 159, 8] float32 inputs in CHANNELS order; tp as log1p(mm), the rest in physical
    units, z-scored with train statistics when standardize=True."""
    r = raw()
    x = np.stack([np.log1p(r[ch]) if ch == "tp" else r[ch] for ch in CHANNELS], axis=-1)
    if standardize:
        mu, sd = scalers(fold)
        x = (x - mu) / sd
    return _readonly(x.astype(np.float32))


class Windows:
    """Lazy [n, 159, 72, F] array: x[i] is the 72 h ending at origin i — step 71 is the
    origin hour (lag 0), step 0 is lag 71. Indexing materialises only what you ask for; the
    whole thing would be several GB, so np.asarray() refuses above 1 GB. Pickles as the
    small base array, so DataLoader workers (spawned on macOS) stay cheap."""

    def __init__(self, x: np.ndarray, origin_idx: np.ndarray):
        self._x = x
        self._origins = np.asarray(origin_idx)
        self._view = sliding_window_view(x, WINDOW, axis=0)           # [T−71, 159, F, 72]
        self._start = self._origins - (WINDOW - 1)
        self.shape = (len(self._start), x.shape[1], WINDOW, x.shape[2])
        self.dtype = x.dtype

    def __reduce__(self):
        return (Windows, (np.array(self._x), self._origins))

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, i):
        return np.ascontiguousarray(np.swapaxes(self._view[self._start[i]], -1, -2))

    def __array__(self, dtype=None, copy=None):
        nbytes = np.prod(self.shape) * np.dtype(self.dtype).itemsize
        if nbytes > 2 ** 30:
            raise MemoryError(f"x_seq would be {nbytes / 2 ** 30:.1f} GB — index batches "
                              "instead (x_seq[idx]), or subsample origins with stride")
        a = self[np.arange(len(self))]
        return a if dtype is None else a.astype(dtype)

    def __repr__(self):
        return f"Windows(shape={self.shape}, dtype={self.dtype})"


def time_features(times: pd.DatetimeIndex) -> np.ndarray:
    """[n, 4] sin/cos of UTC hour-of-day and of day-of-year."""
    h = times.hour.to_numpy() / 24.0
    y = (times.day_of_year.to_numpy() - 1) / 365.25
    return np.stack([np.sin(2 * np.pi * h), np.cos(2 * np.pi * h),
                     np.sin(2 * np.pi * y), np.cos(2 * np.pi * y)], axis=1).astype(np.float32)


@lru_cache(maxsize=None)
def static_table(climatology: bool = False, fold: int | None = None) -> pd.DataFrame:
    """[159 rows] static fields: lat, lon, ERA5 elevation, orography std, land-sea mask, lake
    cover — known for any location.

    climatology=True adds clim_mm_per_day and clim_wet_frac from the train split. They come
    from each county's own labels, so with fold=k the held-out counties (test and buffer) get
    the inverse-distance mean of their 5 nearest training counties instead — which is
    information from neighbours: do not use it in a no-space control."""
    st = spatial.counties()[PHYSICAL].copy()
    if climatology:
        tp = raw()["tp"][split_origins()["train"]]
        clim = {"clim_mm_per_day": tp.mean(0, dtype=np.float64) * 24,
                "clim_wet_frac": (tp > 0.1).mean(0)}
        if fold is not None:
            f = spatial.folds()[fold]
            held, train = np.concatenate([f["test"], f["buffer"]]), f["train"]
            dist = spatial.distance_km()[np.ix_(held, train)]
            near = np.argsort(dist, axis=1, kind="stable")[:, :5]
            w = 1.0 / np.maximum(np.take_along_axis(dist, near, axis=1), 1.0)
            for name, v in clim.items():
                v = v.copy()
                v[held] = (w * v[train][near]).sum(1) / w.sum(1)
                clim[name] = v
        for name, v in clim.items():
            st[name] = v
    return st.astype(np.float32)


# ------------------------------------------------------------------ the loader

def load(split: str, horizon: int = 6, stride: int = 1, standardize: bool = True,
         climatology: bool = False, fold: int | None = None,
         upwind_tau: int = 6, upwind_wind: str = "local", origin_idx=None) -> dict:
    """Everything a sequence, graph or grid model needs for one split and horizon.

    split: train, val, test, test_common (test with stride 6 — what every model reports on),
    or cold24 / cold72 / cold168 (cold-start evaluation origins).
    climatology: add the train-split rain climatology to x_static (off by default).
    origin_idx: explicit origin hour indices instead of the split's (e.g. a cold-start
    episode's history); split is then only a label.
    fold: for RQ4 / N2 — scalers from that fold's training counties only; with climatology,
    held-out counties get interpolated values. Use the same fold for every split of one
    experiment.

    Returns a dict (arrays float32 / int64 / bool, ready for torch, MPS included):
      x_seq        Windows [n, 159, 72, 8]  own history; tp as log1p(mm); z-scored
      x_time       [n, 4]                   sin/cos hour-of-day and day-of-year at the origin
      x_static     [159, S]                 static_names; z-scored across counties
      y_amount     [n, 159, H]              per-hour increments, mm (cumsum → monotone totals)
      y_total      [n, 159]                 mm over (t, t + H]
      y_occ        [n, 159]                 y_total > H / 6 mm
      nbr_idx      [159, 5]                 nearest 5 distinct cells
      upwind_idx   [n, 159, 5]              upwind 5 at each origin; upwind_outside [n, 159]
      wind_frame(i)      -> [..., 159, 159, 2]  along/cross-wind km
      wind_adjacency(i)  -> [..., 159, 159]     the shared upwind kernel, rows sum to 1
                         (i = positions in this split, like x_seq; the functions in
                         src.spatial take absolute hour indices instead)
      adjacency_distance, distance_km [159, 159]
      origin_idx (absolute hour indices), origin_time, county_id, channels, horizon,
      threshold_mm, split, fold, fold_counties, scalers
    """
    o = _resolve(split, stride, origin_idx)
    _notice(split)
    up_idx, up_out = spatial.upwind(upwind_tau, 5, upwind_wind)
    inc, total, occ = targets(o, horizon)
    st = static_table(climatology, fold)
    xs = st.to_numpy(np.float64)
    if standardize:
        xs = (xs - xs.mean(0)) / np.where(xs.std(0) > 0, xs.std(0), 1.0)
    times = raw()["time"][o]
    mu, sd = scalers(fold)
    return {
        "split": split, "horizon": horizon, "threshold_mm": threshold_mm(horizon),
        "fold": fold, "fold_counties": None if fold is None else spatial.folds()[fold],
        "origin_idx": o, "origin_time": times, "county_id": raw()["county_id"],
        "channels": CHANNELS,
        "x_seq": Windows(features(standardize, fold), o),
        "x_time": time_features(times),
        "x_static": xs.astype(np.float32), "static_names": list(st.columns),
        "y_amount": inc, "y_total": total, "y_occ": occ,
        "nbr_idx": np.array(spatial.nearest(5)),
        "upwind_idx": up_idx[o].astype(np.int64), "upwind_outside": up_out[o],
        "wind_frame": lambda i: spatial.wind_frame(o[i]),
        "wind_adjacency": lambda i: spatial.wind_adjacency(o[i]),
        "adjacency_distance": spatial.adjacency_distance(),
        "distance_km": spatial.distance_km().astype(np.float32),
        "scalers": {ch: (float(m), float(s)) for ch, m, s in zip(CHANNELS, mu, sd)},
    }


def tabular(split: str, horizon: int = 6, nbr: str | None = None, k: int = 5,
            stride: int = 1, counties=None, climatology: bool = False,
            fold: int | None = None, upwind_tau: int = 6,
            upwind_wind: str = "local", origin_idx=None) -> dict:
    """Flat features for trees and other tabular models — one row per (origin, county),
    origin-major, with named columns so importance and SHAP read in plain words.

    Own columns: tp_l{0,1,2,3,6,12,24} and tp_sum6 / tp_sum24 (log1p mm; "l3" = 3 h before
    the origin), the other seven channels at lags 0, 3, 6, 24 (physical units), hour/doy
    sin/cos, static columns. nbr=None is the no-space feature set. nbr="nearest" or
    "upwind" adds n{1..k}_tp_l{0,1,3,6} (neighbour rank 1 = nearest or most upwind),
    nmean_tp_l* (log1p of the neighbours' mean mm) and, for upwind, upwind_outside. Not
    standardised; fit any scaler on train only.

    counties: optional county indices to keep as rows (neighbour inputs still come from all
    159). climatology, fold, origin_idx: as in load(). Returns {"X", "y_total", "y_occ",
    "keys", "feature_names", "split", "horizon", "threshold_mm"}.
    """
    if nbr not in (None, "nearest", "upwind"):
        raise ValueError("nbr must be None, 'nearest' or 'upwind'")
    o = _resolve(split, stride, origin_idx)
    _notice(split)
    r = raw()
    rows = np.arange(len(r["county_id"])) if counties is None else np.asarray(counties)
    n, m = len(o), len(rows)
    ltp = np.log1p(r["tp"])
    csum = np.concatenate([np.zeros((1, ltp.shape[1])), np.cumsum(r["tp"], 0, dtype=np.float64)])
    cols = {}
    for lag in OWN_TP_LAGS:
        cols[f"tp_l{lag}"] = ltp[o - lag][:, rows]
    for w in (6, 24):
        cols[f"tp_sum{w}"] = np.log1p(csum[o + 1] - csum[o + 1 - w])[:, rows]
    for ch in CHANNELS[1:]:
        for lag in OTHER_LAGS:
            cols[f"{ch}_l{lag}"] = r[ch][o - lag][:, rows]
    for name, col in zip(TIME_NAMES, time_features(r["time"][o]).T):
        cols[name] = np.repeat(col[:, None], m, axis=1)
    st = static_table(climatology, fold)
    for name in st.columns:
        cols[name] = np.repeat(st[name].to_numpy()[rows][None, :], n, axis=0)
    if nbr is not None:
        if nbr == "nearest":
            idx = np.broadcast_to(spatial.nearest(k)[rows][None], (n, m, k))
        else:
            up_idx, up_out = spatial.upwind(upwind_tau, k, upwind_wind)
            idx = up_idx[o][:, rows].astype(np.int64)
            cols["upwind_outside"] = up_out[o][:, rows]
        for lag in NBR_TP_LAGS:
            mm = r["tp"][o - lag]                                         # [n, 159]
            vals = np.stack([np.take_along_axis(mm, idx[..., j], axis=1) for j in range(k)])
            for j in range(k):
                cols[f"n{j + 1}_tp_l{lag}"] = np.log1p(vals[j])
            cols[f"nmean_tp_l{lag}"] = np.log1p(vals.mean(0))
    _, total, occ = targets(o, horizon)
    X = pd.DataFrame({name: np.asarray(v, dtype=np.float32).ravel() for name, v in cols.items()})
    keys = pd.DataFrame({"origin_time": np.repeat(r["time"][o].to_numpy(), m),
                         "county_id": np.tile(r["county_id"][rows], n)})
    return {"X": X, "y_total": total[:, rows].ravel(), "y_occ": occ[:, rows].ravel(),
            "keys": keys, "feature_names": list(X.columns), "split": split,
            "horizon": horizon, "threshold_mm": threshold_mm(horizon)}


# ------------------------------------------------------------------ RQ4 and N2

def fold(k: int) -> dict:
    """County indices for spatial fold k: {"test", "buffer", "train"}.

    RQ4 protocol: train on train origins × fold["train"] counties, tune / early-stop on val ×
    fold["train"] counties, predict test_common origins × fold["test"] counties (pass fold=k
    to load / tabular). Held-out counties' labels are never used; their inputs are available
    throughout, in training and at test time — the gridded weather exists everywhere, only
    the target at that county is unseen. Every family follows the same rule."""
    return spatial.folds()[k]


def cold_start(K: int, horizon: int = 6, split: str = "test") -> dict:
    """The N2 cold-start protocol for history length K (24, 72 or 168 h).

    split="test": 12 episodes in 2022, one a month, evaluated from the 8th to the 21st.
    split="val": 13 episodes, one per validation week — for tuning, never test.
    Each episode: e0 = evaluation start (absolute hour index); history = origins whose
    H-hour targets end by e0 (the K hours just before e0); eval = evaluation origins at
    stride 6, identical for every K. Load either with load(...) / tabular(..., origin_idx=
    ep["history"]) or origin_idx=ep["eval"]. For heads that predict all 24 hours, take the
    history's labels from history_targets(history, cutoff=e0) so nothing after e0 leaks.

    Information set: the new county's K labelled hours; every county's inputs up to each
    origin; labelled examples from the train split of the fold's training counties. Not
    allowed: any 2022 label of another county, or anything carried between episodes. A
    county is new when its fold is held out (fold(k)["test"]).
    """
    spec = spatial.cold_start_spec()
    if K not in spec["K_hours"]:
        raise ValueError(f"K must be one of {spec['K_hours']}")
    time = raw()["time"]
    if split == "test":
        windows = [(time.get_loc(pd.Timestamp(ep["eval_start"])),
                    time.get_loc(pd.Timestamp(ep["eval_end"]))) for ep in spec["episodes"]]
    elif split == "val":
        val = split_origins()["val"]
        starts = val[np.r_[0, np.flatnonzero(np.diff(val) > 1) + 1]]
        windows = [(s, s + 168) for s in starts]
    else:
        raise ValueError("split must be 'test' or 'val'")
    episodes = []
    for e0, e1 in windows:
        ev = np.arange(e0, e1)
        episodes.append({"e0": int(e0), "history": np.arange(e0 - K, e0 - horizon + 1),
                         "eval": ev[rotating(ev, spec["stride"])]})
    return {"K": K, "horizon": horizon, "split": split, "episodes": episodes,
            "history": np.concatenate([e["history"] for e in episodes]),
            "eval": np.concatenate([e["eval"] for e in episodes])}
