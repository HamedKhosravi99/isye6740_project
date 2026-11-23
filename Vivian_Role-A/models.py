"""Role A models. Each one is fitted on the train split and predicts any split, so the
validation scripts and the single test run call exactly the same code.

  baselines      persistence · 24 h persistence · month × hour climatology · rate persistence ·
                 Lagrangian persistence                                     (the floor)
  LinearSuite    pooled logistic (occurrence) + ridge (amount) on any feature set of
                 common.VARIANTS, and the regime-gated mixture of experts: one such model per
                 regime on the county's own features, mixed by the regime probabilities
  lowrank        forecast the leading EOF scores of the rain field with a VAR, reconstruct all
                 159 counties from the EOF patterns
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from common import (Scaler, cell_position, cfg, data, design, eofs, fit_logistic, fit_ridge,
                    linear_predict, regimes, sigmoid, spatial, train_hours, variant_columns)
from src import baselines as shared_baselines


# ------------------------------------------------------------------ baselines

def _csum() -> np.ndarray:
    tp = data.raw()["tp"].astype(np.float64)
    return np.concatenate([np.zeros((1, tp.shape[1])), np.cumsum(tp, 0)])


def persistence24(d: dict) -> np.ndarray:
    """The total over the same clock window one day earlier: rain over (t − 24, t − 24 + H].
    At H = 24 this is ordinary persistence."""
    c, o, h = _csum(), d["origin_idx"], d["horizon"]
    return c[o - 24 + h + 1] - c[o - 24 + 1]


def lagrangian(d: dict, alpha: float, tau: int = 6, outside_km: float = 25.0) -> np.ndarray:
    """Lagrangian persistence: the latest hourly rain field moves with the wind.

    Rain in hour t + l at a county is the rain of the hour ending at t at the point
    l · α · (ū, v̄) upstream, where (ū, v̄) is the county's own 10 m wind averaged over the last
    tau hours (≤ t only) and α scales it towards the faster flow aloft that steers rain. The
    value is read from the nearest occupied grid cell; if the upstream point is more than
    outside_km from every cell (outside Georgia) the county's own value is used. α = 0 is
    "rate persistence": H × the last hour.
    """
    o, h = d["origin_idx"], d["horizon"]
    tp = data.raw()["tp"]
    now = tp[o].astype(np.float64)                                   # [n, 159]
    if alpha == 0:
        return now * h
    u, v = spatial.winds()
    ub, vb = spatial.trailing_mean(u, tau)[o], spatial.trailing_mean(v, tau)[o]
    lat, lon = spatial.coords()
    reps = spatial.representatives()
    tree = cKDTree(spatial._unit(lat[reps], lon[reps]))
    own = np.broadcast_to(np.arange(len(lat)), now.shape)
    total = np.zeros_like(now)
    rows = np.arange(len(o))[:, None]
    for lead in range(1, h + 1):
        up_lat = lat[None, :] - lead * 3600.0 * alpha * vb / spatial.M_PER_DEG
        up_lon = lon[None, :] - lead * 3600.0 * alpha * ub / (
            spatial.M_PER_DEG * np.cos(np.radians(lat)))[None, :]
        chord, j = tree.query(spatial._unit(up_lat, up_lon).reshape(-1, 3))
        km = (2 * spatial.R_EARTH_KM * np.arcsin(np.clip(chord / 2, 0, 1))).reshape(now.shape)
        src = np.where(km > outside_km, own, reps[j].reshape(now.shape))
        total += now[rows, src]
    return total


def baseline_predictions(d: dict, alpha: float | None = None) -> dict:
    """{variant: (p_occ, mu_total)} for a load() dict. Deterministic forecasts give
    p_occ ∈ {0, 1} (the forecast total above the threshold or not), as in src/baselines.py."""
    thr = d["threshold_mm"]
    out = {"persistence": shared_baselines.persistence(d),
           "climatology": shared_baselines.climatology(d)}
    for name, mu in (("persistence24", persistence24(d)), ("rate", lagrangian(d, 0.0))):
        out[name] = ((mu > thr).astype(np.float32), mu.astype(np.float32))
    if alpha is not None:
        mu = lagrangian(d, alpha)
        out["lagrangian"] = ((mu > thr).astype(np.float32), mu.astype(np.float32))
    return out


# ------------------------------------------------------------------ pooled linear models

class LinearSuite:
    """Pooled logistic (occurrence) + ridge (amount) models for one horizon, on any feature
    set of common.VARIANTS, and the regime-gated mixture of experts.

    The widest feature table is built once per split and each variant takes its columns, so
    every variant sees the same rows and the same standardisation (train statistics).
    """

    def __init__(self, horizon: int, c: dict | None = None, l2: float = 1.0):
        self.h, self.c, self.l2 = horizon, c or cfg(), l2
        tr = design("train", horizon, "both", self.c)
        self.names = tr["feature_names"]
        self.scaler = Scaler(tr["Xn"])
        self.Xtr = self.scaler(tr.pop("Xn"))
        self.y_occ, self.y_tot = tr["y_occ"], tr["y_total"]
        self.models, self._splits = {}, {}

    def cols(self, variant: str) -> np.ndarray:
        return variant_columns(self.names, variant)

    def split(self, split: str) -> dict:
        if split not in self._splits:
            t = design(split, self.h, "both", self.c)
            t["Xs"] = self.scaler(t.pop("Xn"))
            self._splits = {split: t}                      # keep one split in memory
        return self._splits[split]

    def _gate(self, split: str, hard: bool) -> np.ndarray:
        """[n × 159, K] regime probabilities at each row's origin."""
        c = self.c
        post = regimes(c["n_regimes"], c["n_state"], c["mode"], c["gmm_seed"])["post"]
        post = post[data.origins(split)]
        if hard:
            post = np.eye(post.shape[1], dtype=np.float32)[post.argmax(1)]
        return np.repeat(post, 159, axis=0).astype(np.float64)

    def fit(self, variant: str) -> None:
        X = self.Xtr[:, self.cols(variant)]
        self.models[variant] = (fit_logistic(X, self.y_occ, l2=self.l2),
                                fit_ridge(X, self.y_tot, l2=self.l2))

    def predict(self, variant: str, split: str):
        t = self.split(split)
        X = t["Xs"][:, self.cols(variant)]
        b_occ, b_amt = self.models[variant]
        return t, sigmoid(linear_predict(X, b_occ)), linear_predict(X, b_amt)

    def fit_moe(self, hard: bool = False) -> None:
        """One logistic + ridge expert per regime on the county's own features, each fitted
        on all train rows weighted by that regime's probability at the row's origin. The gate
        is the unsupervised GMM posterior; it is not trained on rain."""
        X = self.Xtr[:, self.cols("own")]
        W = self._gate("train", hard)
        self.models["moe-hard" if hard else "moe"] = [
            (fit_logistic(X, self.y_occ, w=W[:, k], l2=self.l2),
             fit_ridge(X, self.y_tot, w=W[:, k], l2=self.l2)) for k in range(W.shape[1])]

    def predict_moe(self, split: str, hard: bool = False):
        t = self.split(split)
        X = t["Xs"][:, self.cols("own")]
        W = self._gate(split, hard)
        p, mu = np.zeros(len(X)), np.zeros(len(X))
        for k, (b_occ, b_amt) in enumerate(self.models["moe-hard" if hard else "moe"]):
            p += W[:, k] * sigmoid(linear_predict(X, b_occ))
            mu += W[:, k] * linear_predict(X, b_amt)
        return t, p, mu


# ------------------------------------------------------------------ low-rank model

def _lowrank_state(r: int, m: int, mode: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Standardised low-rank state Z [T, r + m] (rain EOF scores in mm, then state EOF scores),
    its train scale [r + m], and the rain EOF dict."""
    er = eofs("rain_mm", n=max(r, 20))
    zs = eofs("state", mode, max(m, 20))["scores"][:, :m] if m else np.zeros((len(er["scores"]), 0))
    Z = np.concatenate([er["scores"][:, :r], zs], axis=1).astype(np.float64)
    scale = Z[train_hours()].std(0)
    return Z / scale, scale, er


def _lagged(Z: np.ndarray, o: np.ndarray, p: int, shift: int = 0) -> np.ndarray:
    """[n, 1 + (r+m)·p + 4]: intercept, the state at lags 0 … p−1 and the calendar harmonics of
    hour o + shift."""
    tf = data.time_features(data.raw()["time"][o + shift]).astype(np.float64)
    return np.concatenate([np.ones((len(o), 1))] + [Z[o - l] for l in range(p)] + [tf], axis=1)


def _ridge_multi(X: np.ndarray, Y: np.ndarray, l2: float) -> np.ndarray:
    pen = l2 * np.eye(X.shape[1])
    pen[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + pen, X.T @ Y)


def lowrank_fit(horizon: int, r: int = 10, m: int = 10, p: int = 3, kind: str = "iter",
                mode: str | None = None, l2: float = 1.0, readout: bool = True) -> dict:
    """Linear dynamics in EOF space, then reconstruction.

    State z_t: the leading r EOF scores of the hourly rain field (mm) and the leading m EOF
    scores of the non-precipitation state. kind="iter": a VAR(p) for z_{t+1}, iterated H steps
    (a linear dynamical system); kind="direct": one ridge regression from the same lagged state
    to the H-hour sum of the rain scores. The forecast rain scores times the EOF patterns give
    every county's total (a rank-r forecast field). Occurrence: a logistic readout per county
    of the forecast scores, the state scores at the origin and the reconstructed total.
    """
    mode = mode or cfg()["mode"]
    Z, scale, er = _lowrank_state(r, m, mode)
    tr = train_hours()
    model = {"horizon": horizon, "r": r, "m": m, "p": p, "kind": kind, "mode": mode,
             "scale": scale}
    if kind == "iter":
        model["A"] = _ridge_multi(_lagged(Z, tr, p, shift=1), Z[tr + 1], l2)
    elif kind == "direct":
        target = sum(Z[tr + l, :r] for l in range(1, horizon + 1))
        model["A"] = _ridge_multi(_lagged(Z, tr, p), target, l2)
    else:
        raise ValueError("kind must be 'iter' or 'direct'")
    if not readout:
        return model
    # per-county logistic readout, fitted on the train forecasts
    F, mu = _lowrank_forecast(model, tr)
    _, _, occ = data.targets(tr, horizon)
    feats = _readout_features(F, mu, Z[tr, r:])
    fs = Scaler(feats.reshape(-1, feats.shape[-1]))
    model["readout_scaler"] = fs
    model["readout"] = [fit_logistic(fs(feats[:, c]), occ[:, c], l2=1.0)
                        for c in range(occ.shape[1])]
    model["n_params"] = int(model["A"].size + len(model["readout"]) * len(model["readout"][0])
                            + r * 152)
    return model


def _lowrank_forecast(model: dict, o: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(forecast H-hour sum of the standardised rain scores [n, r], county totals [n, 159])."""
    r, m, p, h = model["r"], model["m"], model["p"], model["horizon"]
    Z, scale, er = _lowrank_state(r, m, model["mode"])
    if model["kind"] == "direct":
        F = _lagged(Z, o, p) @ model["A"]
    else:
        hist = [Z[o - l] for l in range(p)]                          # newest first
        F = np.zeros((len(o), r))
        for step in range(1, h + 1):
            tf = data.time_features(data.raw()["time"][o + step]).astype(np.float64)
            x = np.concatenate([np.ones((len(o), 1))] + hist + [tf], axis=1)
            z_next = x @ model["A"]
            F += z_next[:, :r]
            hist = [z_next] + hist[:-1]
    field = h * er["mean"][None, :] + (F * scale[:r]) @ er["components"][:r]   # [n, 152] mm
    return F, field[:, cell_position()]


def _readout_features(F, mu, zs) -> np.ndarray:
    """[n, 159, r + m + 1]: the shared forecast factors plus the county's reconstructed total."""
    n, n_cty = mu.shape
    shared = np.concatenate([F, zs], axis=1)
    return np.concatenate([np.broadcast_to(shared[:, None, :], (n, n_cty, shared.shape[1])),
                           np.log1p(np.maximum(mu, 0.0))[:, :, None]], axis=2)


def lowrank_predict(model: dict, split: str):
    d = data.load(split, model["horizon"])
    o = d["origin_idx"]
    F, mu = _lowrank_forecast(model, o)
    if "readout" not in model:
        return d, None, mu
    Z, _, _ = _lowrank_state(model["r"], model["m"], model["mode"])
    feats = _readout_features(F, mu, Z[o, model["r"]:])
    fs = model["readout_scaler"]
    p = np.stack([sigmoid(linear_predict(fs(feats[:, c]), b))
                  for c, b in enumerate(model["readout"])], axis=1)
    return d, p, mu


def lowrank_oracle(horizon: int, r: int, split: str) -> np.ndarray:
    """County totals reconstructed from the TRUE future scores of the leading r rain EOFs — the
    error floor of any rank-r forecast (a diagnostic, not a forecast)."""
    er = eofs("rain_mm", n=max(r, 20))
    o = data.origins(split)
    F = sum(er["scores"][o + l, :r].astype(np.float64) for l in range(1, horizon + 1))
    field = horizon * er["mean"][None, :] + F @ er["components"][:r]
    return field[:, cell_position()]
