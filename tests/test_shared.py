"""Acceptance tests for the Phase 3 shared package.

    python -m pytest tests/ -q          (from the repo root; about a minute, no network)

The test split is only ever scored here with oracle or synthetic predictions, which carry no
information that could steer a model.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data, score as sc, spatial   # noqa: E402

RNG = np.random.default_rng(0)


@pytest.fixture(scope="module")
def tp():
    return data.raw()["tp"]


# ------------------------------------------------------------------ targets and windows

@pytest.mark.parametrize("h", data.HORIZONS)
def test_target_alignment(tp, h):
    o = data.origins("val")
    inc, total, occ = data.targets(o, h)
    for _ in range(200):
        i, c, k = RNG.integers(len(o)), RNG.integers(159), RNG.integers(h)
        assert inc[i, c, k] == tp[o[i] + 1 + k, c]          # hour t+1+k: after the origin
    assert np.allclose(total, inc.sum(-1), atol=1e-4)
    assert np.array_equal(occ, total > h / 6)


def test_horizons_nest():
    o = data.origins("val")
    inc24, _, _ = data.targets(o, 24)
    for h in data.HORIZONS:
        _, total, _ = data.targets(o, h)
        assert np.allclose(np.cumsum(inc24, -1)[..., h - 1], total, atol=1e-4)


def test_precipitation_is_hour_ending():
    """ERA5 builds hourly rain from forecasts started at 06 and 18 UTC. If each value covers
    the hour ending at its stamp, the forecast switch falls between stamps 06→07 and 18→19."""
    tp, hour = data.raw()["tp"], data.raw()["time"].hour.to_numpy()
    r = {h: np.corrcoef(tp[:-1][hour[:-1] == h].ravel(), tp[1:][hour[:-1] == h].ravel())[0, 1]
         for h in (5, 6, 7)}
    assert r[6] < r[5] - 0.2 and r[6] < r[7] - 0.2


def test_windows_end_at_origin():
    d = data.load("val", 6)
    x = data.features(True)
    for i in RNG.integers(len(d["x_seq"]), size=20):
        w, o = d["x_seq"][i], d["origin_idx"][i]
        assert w.shape == (159, 72, 8)
        assert np.array_equal(w[:, -1], x[o]) and np.array_equal(w[:, 0], x[o - 71])
    assert d["x_seq"][np.arange(4)].shape == (4, 159, 72, 8)
    with pytest.raises(MemoryError):
        np.asarray(data.load("train", 6)["x_seq"])


# ------------------------------------------------------------------ splits and leakage

def test_splits_disjoint_and_embargoed():
    s = data.split_origins()
    tr, held = s["train"], np.sort(np.concatenate([s["val"], s["test"]]))
    assert not (set(tr) & set(held)) and not (set(s["val"]) & set(s["test"]))
    j = np.searchsorted(held, tr)
    gap = np.minimum(np.abs(tr - held[np.clip(j, 0, len(held) - 1)]),
                     np.abs(tr - held[np.clip(j - 1, 0, len(held) - 1)]))
    # sample windows [t − 71, t + 24] are disjoint iff origins are ≥ 96 h apart
    assert gap.min() >= data.WINDOW + data.MAX_H


def test_split_contents():
    time = data.raw()["time"]
    s = data.split_origins()
    assert set(time[s["test"]].year) == {2022} and set(time[s["val"]].year) == {2021}
    assert set(time[s["val"]].month) == set(range(1, 13))
    assert len(s["val"]) == 13 * 168 and len(s["test"]) == 8736
    common = data.origins("test_common")
    hours = np.bincount(time[common].hour, minlength=24)
    assert len(common) == 1456 and hours.min() >= 60 and hours.max() <= 61   # every hour, evenly
    assert np.bincount(common // 24).max() == 4                                 # 4 origins a day


def test_scalers_and_climatology_use_train_only(monkeypatch):
    before_sc = data.scalers()
    before_st = data.static_table().copy()
    r = dict(data.raw())
    held = np.concatenate([data.split_origins()["val"], data.split_origins()["test"]])
    for ch in data.CHANNELS:
        x = np.array(r[ch])
        x[held] = x[held] * 3 + 7
        r[ch] = x
    monkeypatch.setattr(data, "raw", lambda: r)
    data.scalers.cache_clear()
    data.static_table.cache_clear()
    try:
        after_sc, after_st = data.scalers(), data.static_table()
        assert np.array_equal(before_sc[0], after_sc[0]) and np.array_equal(before_sc[1], after_sc[1])
        pd.testing.assert_frame_equal(before_st, after_st)
    finally:
        data.scalers.cache_clear()
        data.static_table.cache_clear()


def test_held_out_counties_do_not_shape_their_own_features(monkeypatch):
    """With fold=k, nothing fitted may depend on the held-out counties' data."""
    k = 2
    f = spatial.folds()[k]
    held = np.concatenate([f["test"], f["buffer"]])
    before_sc, before_st = data.scalers(k), data.static_table(True, k).copy()
    before_all = data.static_table(True, None).copy()
    r = dict(data.raw())
    for ch in data.CHANNELS:
        x = np.array(r[ch])
        x[:, held] = x[:, held] * 3 + 7
        r[ch] = x
    monkeypatch.setattr(data, "raw", lambda: r)
    data.scalers.cache_clear()
    data.static_table.cache_clear()
    try:
        after_sc, after_st = data.scalers(k), data.static_table(True, k)
        assert np.array_equal(before_sc[0], after_sc[0]) and np.array_equal(before_sc[1], after_sc[1])
        pd.testing.assert_frame_equal(before_st, after_st)
        assert not data.static_table(True, None).equals(before_all)   # without fold= it would move
    finally:
        data.scalers.cache_clear()
        data.static_table.cache_clear()


# ------------------------------------------------------------------ spatial

def test_upwind_uses_only_the_past(monkeypatch):
    u, v = spatial.winds()
    t = 15000
    base, _ = spatial.upwind(6)
    u2, v2 = np.array(u), np.array(v)
    u2[t + 1:] = -u2[t + 1:] * 5
    v2[t + 1:] = -v2[t + 1:] * 5
    monkeypatch.setattr(spatial, "winds", lambda: (u2, v2))
    spatial.upwind.cache_clear()
    try:
        moved, _ = spatial.upwind(6)
        assert np.array_equal(base[: t + 1], moved[: t + 1])
        assert not np.array_equal(base[t + 1:], moved[t + 1:])
    finally:
        spatial.upwind.cache_clear()


def test_neighbours_distinct():
    cell = spatial.cell_of()
    nb = spatial.nearest(5)
    assert np.array_equal(nb, np.load(spatial.SPATIAL / "nbr_idx.npy"))
    up, _ = spatial.upwind(6)
    for idx in (nb, up[RNG.integers(len(up), size=50)].reshape(-1, 5)):
        rows = np.arange(len(idx)) % 159
        assert (cell[idx] != cell[rows][:, None]).all()            # no self, no twin
        srt = np.sort(cell[idx], axis=1)
        assert (np.diff(srt, axis=1) > 0).all()                     # no repeated cell


def test_wind_frame_matches_direct_computation():
    t = np.array([123, 4567])
    wf = spatial.wind_frame(t)
    u, v = spatial.winds()
    lat, lon = spatial.coords()
    for b, i, j in [(0, 3, 40), (1, 100, 7), (1, 58, 59)]:
        ex = np.radians(lon[j] - lon[i]) * 6371 * np.cos(np.radians(lat[i]))
        ny = np.radians(lat[j] - lat[i]) * 6371
        s = np.hypot(u[t[b], i], v[t[b], i])
        wx, wy = (u[t[b], i] / s, v[t[b], i] / s) if s >= 0.5 else (0.0, 0.0)
        assert np.isclose(wf[b, i, j, 0], ex * wx + ny * wy, atol=1e-3)
        assert np.isclose(wf[b, i, j, 1], wx * ny - wy * ex, atol=1e-3)
    w = spatial.wind_adjacency(t, normalize=False)
    assert w.shape == (2, 159, 159) and (w >= 0).all() and (np.diagonal(w, axis1=1, axis2=2) == 0).all()


def test_graphs_and_regions():
    a = spatial.contiguity()
    from scipy.sparse.csgraph import connected_components
    assert (a == a.T).all() and np.diagonal(a).sum() == 0
    assert connected_components(a, directed=False)[0] == 1          # ICAR needs no islands
    r = spatial.regions()
    assert r["membership"].shape == (159, 9) and (r["membership"].sum(1) == 1).all()
    assert (r["adjacency"] == r["adjacency"].T).all()
    nw, se = r["names"].index("Northwest"), r["names"].index("Southeast")
    assert r["centroid"][nw, 0] > r["centroid"][se, 0] and r["centroid"][nw, 1] < r["centroid"][se, 1]
    g = spatial.grid_mask()
    assert g.shape == (18, 19) and g.sum() == 152
    x = RNG.random((3, 159))
    x[:, [j for _, j in spatial.twins()]] = x[:, [i for i, _ in spatial.twins()]]
    assert np.allclose(spatial.from_grid(spatial.to_grid(x)), x)


def test_folds():
    f = spatial.folds()
    d = spatial.distance_km()
    assert sorted(np.bincount(f["fold_of"])) == sorted(len(f[k]["test"]) for k in range(5))
    for i, j in spatial.twins():
        assert f["fold_of"][i] == f["fold_of"][j]
    lat = spatial.coords()[0]
    for k in range(5):
        te, tr, bu = f[k]["test"], f[k]["train"], f[k]["buffer"]
        assert not (set(te) & set(tr)) and not (set(te) & set(bu)) and not (set(tr) & set(bu))
        assert len(te) + len(tr) + len(bu) == 159
        assert d[np.ix_(tr, te)].min() > 50
        if k < 4:
            assert lat[f[k]["test"]].min() > lat[f[k + 1]["test"]].max()   # contiguous bands


def test_cold_start():
    evals = None
    for K in (24, 72, 168):
        cs = data.cold_start(K, horizon=6)
        if evals is not None:
            assert np.array_equal(cs["eval"], evals)                     # same rows for every K
        evals = cs["eval"]
        for ep in cs["episodes"]:
            assert ep["history"].max() + 6 <= ep["e0"] <= ep["eval"].min()   # labels end by e0
            assert ep["history"].min() == ep["e0"] - K
    assert len(evals) == 12 * 14 * 4
    assert set(data.raw()["time"][evals].year) == {2022}


def test_tabular():
    t = data.tabular("val", 6, nbr="upwind", stride=6)
    d = data.load("val", 6, stride=6)
    assert len(t["X"]) == len(d["origin_idx"]) * 159
    assert np.allclose(t["y_total"], d["y_total"].ravel())
    i, c = 10, 37
    row = i * 159 + c
    o = d["origin_idx"][i]
    assert t["keys"].iloc[row]["county_id"] == d["county_id"][c]
    assert np.isclose(t["X"].iloc[row]["tp_l3"], np.log1p(data.raw()["tp"][o - 3, c]))
    j = d["upwind_idx"][i, c, 1]
    assert np.isclose(t["X"].iloc[row]["n2_tp_l1"], np.log1p(data.raw()["tp"][o - 1, j]))


# ------------------------------------------------------------------ scorer

def _oracle(split, h):
    t = sc.truth(split, h)
    return pd.DataFrame({"origin_time": t["origin_time"], "county_id": t["county_id"],
                         "p_occ": t["occ_true"].astype(float), "mu_total": t["y_true"],
                         "y_total": t["y_true"], "y_occ": t["occ_true"]})


def test_weighted_metrics_match_sklearn():
    from sklearn.metrics import average_precision_score, roc_auc_score
    for _ in range(20):
        n = RNG.integers(50, 400)
        y = RNG.random(n) < 0.3
        s = np.round(RNG.random(n) + 0.7 * y, 1)                         # many ties
        w = RNG.integers(0, 4, size=n).astype(float)
        if w[y].sum() == 0 or w[~y].sum() == 0:
            continue
        assert np.isclose(sc._auroc(w[None], s, y)[0], roc_auc_score(y, s, sample_weight=w))
        assert np.isclose(sc._average_precision(w[None], s, y)[0],
                          average_precision_score(y, s, sample_weight=w))


def test_oracle_scores_perfectly():
    s = sc.score(_oracle("test_common", 6), horizon=6, split="test_common", n_boot=50)
    assert np.isclose(s.summary.loc["rmse", "value"], 0, atol=1e-5)
    assert np.isclose(s.summary.loc["auroc", "value"], 1)
    assert s.info["n_blocks"] == 52 and s.info["n_counties"] == 159


def test_compare_same_file_is_zero():
    f = _oracle("val", 6)
    f["mu_total"] = f["mu_total"] + RNG.normal(0, 1, len(f))
    out = sc.compare(f, f, horizon=6, split="val", n_boot=50)
    assert np.allclose(out["diff"], 0) and (out["p"] == 1).all()


def test_validation_catches_shift_and_gaps():
    # the classic bug: labels taken one hour too late
    f = _oracle("val", 6)
    _, late, late_occ = data.targets(data.origins("val") + 1, 6)
    shifted = f.assign(y_total=late.ravel(), y_occ=late_occ.ravel())
    with pytest.raises(ValueError, match="misaligned.*1 h later"):
        sc.validate(shifted, 6, "val")
    f = _oracle("test_common", 6)
    with pytest.raises(ValueError, match="missing"):
        sc.validate(f.iloc[:-159], 6, "test_common")
    with pytest.raises(ValueError, match="not in split"):
        sc.validate(_oracle("val", 6).head(10), 6, "test_common", allow_partial=True)


def test_holm():
    assert np.allclose(sc.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_spatial_artefacts_documented():
    readme = (spatial.SPATIAL / "README.md").read_text()
    for p in spatial.SPATIAL.glob("*"):
        if p.suffix in {".npy", ".json", ".parquet"}:
            assert p.name in readme
    json.loads((spatial.SPATIAL / "folds.json").read_text())


# ------------------------------------------------------------------ fixes from the review

def test_windows_pickle_small():
    import pickle
    w = data.load("val", 6)["x_seq"]
    blob = pickle.dumps(w)
    assert len(blob) < 1.2 * data.features(True).nbytes          # not the 9 GB of the view
    assert np.array_equal(pickle.loads(blob)[5], w[5])


def test_climatology_is_opt_in():
    assert data.load("val", 6)["static_names"] == data.PHYSICAL
    assert data.load("val", 6, climatology=True)["static_names"] == data.PHYSICAL + data.CLIMATOLOGY
    assert data.tabular("val", 6, stride=24)["X"].columns.intersection(data.CLIMATOLOGY).empty


def test_dtypes_ready_for_torch():
    d = data.load("val", 6)
    for k in ("x_time", "x_static", "y_amount", "y_total", "adjacency_distance", "distance_km"):
        assert d[k].dtype == np.float32, k
    assert d["x_seq"][0].dtype == np.float32 and d["wind_frame"](0).dtype == np.float32
    assert d["wind_adjacency"]([0, 1]).dtype == np.float32
    assert d["upwind_idx"].dtype == np.int64 and d["nbr_idx"].dtype == np.int64


def test_wind_adjacency_rows_are_valid():
    t = np.arange(0, 26304, 97)
    A = spatial.wind_adjacency(t)
    assert np.allclose(A.sum(-1), 1, atol=1e-5)
    assert (np.diagonal(A, axis1=1, axis2=2) > 0).all()            # self-loop: no empty rows
    W = spatial.wind_adjacency(t, normalize=False)
    assert (W >= 0).all() and W.max() <= 1.0


def test_cold_start_val_and_masking():
    cs = data.cold_start(72, horizon=6, split="val")
    assert len(cs["episodes"]) == 13
    val = set(data.origins("val"))
    assert set(cs["eval"]) <= val and not (set(cs["history"]) & val)
    for ep in data.cold_start(168, horizon=24)["episodes"]:
        y = data.history_targets(ep["history"], cutoff=ep["e0"], horizon=24)
        hour = np.broadcast_to((ep["history"][:, None] + 1 + np.arange(24))[:, None, :], y.shape)
        assert np.isnan(y[hour > ep["e0"]]).all() and not np.isnan(y[hour <= ep["e0"]]).any()
    assert set(data.origins("cold24")) <= set(data.origins("test_common"))


def test_names_and_seeds(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        sc.pred_path("gcn_iso", "lstm", 6, "val")
    assert sc.parse_name("gcn-iso_lstm__H6__test_common__s2.parquet")["seed"] == 2
    assert sc.parse_name("gcn-iso_lstm__H6__test_common.parquet")["split"] == "test_common"
    monkeypatch.setattr(sc, "PRED_DIR", tmp_path)
    d = data.load("val", 6)
    paths = []
    for s in range(3):
        p = np.clip(d["y_occ"] * 0.6 + RNG.random(d["y_occ"].shape) * 0.4, 0, 1)
        mu = d["y_total"] + RNG.normal(0, 1, d["y_total"].shape)
        paths.append(sc.save_predictions(d, p, mu, family="toy", variant="a", seed=s))
    s = sc.score(paths, n_boot=50)
    assert s.info["n_runs"] == 3 and "seed_sd" in s.summary.columns
    assert np.allclose(sc.compare(paths, paths, n_boot=50)["diff"], 0)


def test_season_scoring():
    f = _oracle("val", 6)
    f["mu_total"] = f["mu_total"] * 0.5
    s = sc.score(f, horizon=6, split="val", season="JJA", n_boot=50)
    months = data.raw()["time"][data.origins("val")].month
    assert s.info["n_rows"] == np.isin(months, (6, 7, 8)).sum() * 159


def test_pooled_ece():
    """p = the in-sample month × hour frequency, pooled over counties, is calibrated within
    every bin, so the pooled ECE is exactly 0 — while the per-county noise floor is not."""
    f = _oracle("val", 6)
    key = f["origin_time"].dt.month * 100 + f["origin_time"].dt.hour
    f["p_occ"] = f.groupby(key)["y_occ"].transform("mean")
    s = sc.score(f, horizon=6, split="val", n_boot=20)
    assert s.summary.loc["ece", "value"] < 1e-9


def test_explicit_origins_for_cold_start():
    ep = data.cold_start(72, horizon=6, split="val")["episodes"][3]
    h = data.tabular("val", 6, nbr="nearest", origin_idx=ep["history"], counties=[10])
    assert len(h["X"]) == len(ep["history"])
    _, total, _ = data.targets(ep["history"], 6)
    assert np.allclose(h["y_total"], total[:, 10])
    d = data.load("val", 6, origin_idx=ep["eval"])
    assert np.array_equal(d["origin_idx"], ep["eval"]) and d["x_seq"].shape[0] == len(ep["eval"])
    with pytest.raises(ValueError):
        data.load("val", 6, origin_idx=[5])                      # no 72 h window before it


def test_compare_partial_validation_subsets():
    f = _oracle("val", 6)
    sub = f[f["origin_time"].dt.hour % 6 == 0]
    g = sub.assign(mu_total=sub["mu_total"] + 1.0)
    out = sc.compare(g, sub, horizon=6, split="val", n_boot=50, allow_partial=True)
    assert out.loc["rmse", "diff"] > 0
    with pytest.raises(ValueError, match="missing"):
        sc.compare(g, sub, horizon=6, split="val", n_boot=50)
