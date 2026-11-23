"""Helpers shared by the Role A scripts (regions, regimes, low-rank model, N4 contrast).

Everything is built on the shared package — `src.data` for data, splits and features,
`src.score` for prediction files and scoring. What is added here is only what Role A needs on
top of it:

  * statewide ("global") summaries of the weather at the forecast origin: EOF scores of the
    non-precipitation state, EOF scores of the rain field, and GMM regime probabilities;
  * a pooled linear model (logistic for occurrence, ridge for amount) fitted by Newton steps,
    with optional sample weights — the experts of the regime-gated mixture;
  * one fixed gradient-boosting model (scikit-learn HistGradientBoosting) for the N4 contrast.

No leakage: every fitted statistic (seasonal-diurnal cycle, standardisation, EOFs, GMM) uses
the hours of the train split only, and every feature at origin t uses data at or before t.
"""
from __future__ import annotations

import json
import os
import sys
import time
from functools import lru_cache
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data, spatial            # noqa: E402
from src import score as S               # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS, FIGURES, ARTEFACTS, MODELS = (HERE / d for d in ("results", "figures", "artefacts", "models"))
for _d in (RESULTS, FIGURES, ARTEFACTS, MODELS):
    _d.mkdir(exist_ok=True)

STATE_CH = ["t2m", "d2m", "u10", "v10", "msl", "tcc", "tcwv"]     # the non-precipitation state
SEASONS = ("DJF", "MAM", "JJA", "SON")
SEEDS = (0, 1, 2)
THREADS = int(os.environ.get("A_THREADS", "8"))

# Defaults for the global summaries. 03_regimes.py selects them on validation and writes
# results/regime_selected.json; cfg() returns the selected values once that file exists.
DEFAULT_CFG = {"mode": "anom", "n_state": 10, "n_regimes": 8, "n_state_feat": 20, "n_rain": 10,
               "gmm_seed": 0,
               "state_lags": [0, 6], "rain_lags": [0, 1, 3, 6]}


def cfg() -> dict:
    p = RESULTS / "regime_selected.json"
    return {**DEFAULT_CFG, **(json.loads(p.read_text())["cfg"] if p.exists() else {})}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, default=float))


def read_json(path: Path):
    return json.loads(path.read_text())


def md_table(df: pd.DataFrame, fmt: str = "{:.4f}") -> str:
    """A DataFrame as a GitHub markdown table (floats through fmt)."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else fmt.format(v)
        return str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


# ------------------------------------------------------------------ statewide summaries

def train_hours() -> np.ndarray:
    """Hours used for every fitted statistic: the origins of the train split."""
    return data.split_origins()["train"]


def harmonics(times: pd.DatetimeIndex, n_year: int = 2, n_day: int = 2) -> np.ndarray:
    """[n, 25] smooth seasonal × diurnal design: intercept, annual and daily harmonics and
    their products. Regressing a variable on it gives its mean seasonal-diurnal cycle."""
    doy = (times.day_of_year.to_numpy() - 1 + times.hour.to_numpy() / 24.0) / 365.25
    hod = times.hour.to_numpy() / 24.0
    yr = [f(2 * np.pi * k * doy) for k in range(1, n_year + 1) for f in (np.sin, np.cos)]
    dy = [f(2 * np.pi * k * hod) for k in range(1, n_day + 1) for f in (np.sin, np.cos)]
    cols = [np.ones(len(times))] + yr + dy + [a * b for a in yr for b in dy]
    return np.stack(cols, axis=1)


@lru_cache(maxsize=None)
def _state_matrix(mode: str) -> tuple[np.ndarray, np.ndarray]:
    """([T, 7 × 152] standardised state, [T, 7 × 152] physical anomalies). One column per
    variable and distinct grid cell (twins counted once).

    mode="raw":  each column z-scored — seasons and time of day stay in the state.
    mode="anom": the mean seasonal-diurnal cycle (harmonic regression, train hours) is removed
                 first, so the state describes the weather situation rather than the calendar.
    """
    r = data.raw()
    reps = spatial.representatives()
    X = np.concatenate([r[ch][:, reps] for ch in STATE_CH], axis=1).astype(np.float64)
    tr = train_hours()
    Hm = harmonics(r["time"])
    beta = np.linalg.lstsq(Hm[tr], X[tr], rcond=None)[0]
    anom = X - Hm @ beta
    if mode == "anom":
        Z = anom
    elif mode == "raw":
        Z = X - X[tr].mean(0)
    else:
        raise ValueError("mode must be 'anom' or 'raw'")
    Z = Z / Z[tr].std(0)
    return Z.astype(np.float32), anom.astype(np.float32)


@lru_cache(maxsize=None)
def cell_position() -> np.ndarray:
    """[159] position of each county's grid cell among the 152 distinct cells
    (spatial.representatives() order), so field[:, cell_position()] expands a [.., 152] field
    to the 159 counties."""
    reps = spatial.representatives()
    pos = {c: i for i, c in enumerate(spatial.cell_of()[reps])}
    out = np.array([pos[c] for c in spatial.cell_of()])
    assert (spatial.cell_of()[reps][out] == spatial.cell_of()).all()
    return out


def state_anomalies() -> np.ndarray:
    """[T, 7, 152] physical-unit anomalies from the train seasonal-diurnal cycle (for regime
    composites)."""
    a = _state_matrix("anom")[1]
    return a.reshape(len(a), len(STATE_CH), -1)


@lru_cache(maxsize=None)
def rain_field(kind: str) -> np.ndarray:
    """[T, 152] hourly rain on the distinct cells: kind="log" → log1p(mm), "mm" → mm."""
    tp = data.raw()["tp"][:, spatial.representatives()].astype(np.float64)
    return np.log1p(tp) if kind == "log" else tp


@lru_cache(maxsize=None)
def eofs(kind: str, mode: str = "anom", n: int = 20) -> dict:
    """PCA fitted on the train hours.

    kind: "state" (standardised non-precipitation state), "rain_log" or "rain_mm" (centred
    rain field). Returns scores [T, n] for every hour, components [n, D], explained variance
    ratio [n] (all components: evr_all), and the train mean [D]. Signs are fixed so each
    component's largest-magnitude loading is positive.
    """
    Z = _state_matrix(mode)[0].astype(np.float64) if kind == "state" else rain_field(kind[5:])
    tr = train_hours()
    mean = Z[tr].mean(0)
    A = Z[tr] - mean
    w, V = np.linalg.eigh(A.T @ A / (len(A) - 1))
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order]
    comp = V[:, :n].T
    comp = comp * np.sign(comp[np.arange(n), np.abs(comp).argmax(1)])[:, None]
    return {"scores": ((Z - mean) @ comp.T).astype(np.float32), "components": comp,
            "evr": w[:n] / w.sum(), "evr_all": w / w.sum(), "mean": mean}


@lru_cache(maxsize=None)
def regimes(K: int, m: int, mode: str = "anom", seed: int = 0) -> dict:
    """K weather regimes: a full-covariance Gaussian mixture on the leading m state EOFs,
    fitted on the train hours. Returns post [T, K] (probabilities at every hour, computed from
    that hour's state only), hard [T], the fitted mixture, bic (train) and order.

    Regimes are numbered from wettest to driest by their train-split chance of rain in the
    next 6 h — a naming convention only; the mixture itself never sees rain."""
    from sklearn.mixture import GaussianMixture
    sc = eofs("state", mode, max(m, 20))["scores"][:, :m].astype(np.float64)
    tr = train_hours()
    gmm = GaussianMixture(K, covariance_type="full", n_init=5, reg_covar=1e-4,
                          random_state=seed).fit(sc[tr])
    post = gmm.predict_proba(sc)
    _, _, occ = data.targets(tr, 6)
    wet = np.array([(post[tr, k] @ occ.mean(1)) / post[tr, k].sum() for k in range(K)])
    order = np.argsort(-wet)
    post = post[:, order].astype(np.float32)
    return {"post": post, "hard": post.argmax(1), "gmm": gmm, "order": order,
            "bic": float(gmm.bic(sc[tr])), "wet": wet[order]}


def global_features(origin_idx: np.ndarray, parts=("regime", "state", "rain"),
                    c: dict | None = None) -> tuple[np.ndarray, list[str]]:
    """Statewide inputs at each origin, [n, G] — the same numbers for every county.

    regime: the K regime probabilities at the origin;
    state:  the leading 20 state EOF scores at the origin and 6 h before (the statewide state
            itself, compressed linearly — not limited to the EOFs the regimes were built on);
    rain:   the leading EOF scores of the statewide log1p rain field at lags 0, 1, 3, 6 h.
    """
    c = c or cfg()
    o = np.asarray(origin_idx)
    cols, names = [], []
    if "regime" in parts:
        post = regimes(c["n_regimes"], c["n_state"], c["mode"], c["gmm_seed"])["post"]
        cols.append(post[o])
        names += [f"g_regime{k}" for k in range(post.shape[1])]
    if "state" in parts:
        sc = eofs("state", c["mode"], 20)["scores"][:, :c["n_state_feat"]]
        for lag in c["state_lags"]:
            cols.append(sc[o - lag])
            names += [f"g_state{j}_l{lag}" for j in range(sc.shape[1])]
    if "rain" in parts:
        sc = eofs("rain_log", n=max(c["n_rain"], 20))["scores"][:, :c["n_rain"]]
        for lag in c["rain_lags"]:
            cols.append(sc[o - lag])
            names += [f"g_rain{j}_l{lag}" for j in range(sc.shape[1])]
    return np.concatenate(cols, axis=1).astype(np.float32), names


# ------------------------------------------------------------------ feature sets

# own:   "full" = the shared no-space control, tabular(nbr=None); "rain" = the county's own
#        rain history, calendar and static fields only (for the regime-vs-raw-variables ladder)
# nbr:   None or "nearest" (the shared nearest-5 rain features) — LOCAL information
# glob:  parts of global_features() — GLOBAL information
VARIANTS = {
    "own":      dict(own="full", nbr=None, glob=()),
    "local":    dict(own="full", nbr="nearest", glob=()),
    "global":   dict(own="full", nbr=None, glob=("regime", "state", "rain")),
    "both":     dict(own="full", nbr="nearest", glob=("regime", "state", "rain")),
    # what in "global" carries the gain
    "regime":   dict(own="full", nbr=None, glob=("regime",)),
    "state":    dict(own="full", nbr=None, glob=("state",)),
    "grain":    dict(own="full", nbr=None, glob=("rain",)),
    # regime-vs-raw-variables ladder, from the county's own rain history
    "rainonly":        dict(own="rain", nbr=None, glob=()),
    "rainonly-regime": dict(own="rain", nbr=None, glob=("regime",)),
    "rainonly-state":  dict(own="rain", nbr=None, glob=("state",)),
}
N4_CORE = ("own", "local", "global", "both")


def design(split: str, horizon: int, variant: str, c: dict | None = None, **kw) -> dict:
    """tabular() for a variant: X float32 [n × 159, F], names, plus the tabular dict's keys
    (y_total, y_occ, keys, split, horizon) so it can go straight to save_predictions."""
    v = VARIANTS[variant]
    t = data.tabular(split, horizon, nbr=v["nbr"], **kw)
    X = t.pop("X")
    names = list(X.columns)
    if v["own"] == "rain":
        names = [n for n in names if not n.split("_")[0] in STATE_CH]
    Xn = X[names].to_numpy(np.float32)
    if v["glob"]:
        o = data.origins(split, kw.get("stride", 1)) if kw.get("origin_idx") is None \
            else np.asarray(kw["origin_idx"])
        G, gnames = global_features(o, v["glob"], c)
        n_cty = len(Xn) // len(o)
        Xn = np.concatenate([Xn, np.repeat(G, n_cty, axis=0)], axis=1)
        names += gnames
    t["Xn"], t["feature_names"] = Xn, names
    return t


def variant_columns(names: list[str], variant: str) -> np.ndarray:
    """Column indices of a variant inside the widest feature set (design(..., "both")), so one
    table per split serves every variant."""
    import re
    v = VARIANTS[variant]
    keep = []
    for i, n in enumerate(names):
        if n.startswith("g_regime"):
            ok = "regime" in v["glob"]
        elif n.startswith("g_state"):
            ok = "state" in v["glob"]
        elif n.startswith("g_rain"):
            ok = "rain" in v["glob"]
        elif re.match(r"n(\d+|mean)_tp_", n) or n == "upwind_outside":
            ok = v["nbr"] == "nearest"
        elif n.split("_")[0] in STATE_CH:
            ok = v["own"] == "full"
        else:
            ok = True
        if ok:
            keep.append(i)
    return np.array(keep)


def origin_major(a: np.ndarray, n_origins: int) -> np.ndarray:
    """Flat tabular order (origin-major) → [n_origins, 159]."""
    return np.asarray(a).reshape(n_origins, -1)


# ------------------------------------------------------------------ linear models

def _gram(X: np.ndarray, w: np.ndarray | None, v: np.ndarray, chunk: int = 200_000):
    """X'ᵀ diag(w) X' and X'ᵀ (w ∘ v) with X' = [1, X], accumulated in float64 chunks."""
    p = X.shape[1] + 1
    G, b = np.zeros((p, p)), np.zeros(p)
    for s in range(0, len(X), chunk):
        Xc = np.concatenate([np.ones((min(chunk, len(X) - s), 1)), X[s:s + chunk]], axis=1)
        wc = None if w is None else w[s:s + chunk]
        Xw = Xc if wc is None else Xc * wc[:, None]
        G += Xw.T @ Xc
        b += Xw.T @ v[s:s + chunk]
    return G, b


def linear_predict(X: np.ndarray, beta: np.ndarray, chunk: int = 500_000) -> np.ndarray:
    out = np.empty(len(X))
    for s in range(0, len(X), chunk):
        out[s:s + chunk] = X[s:s + chunk] @ beta[1:] + beta[0]
    return out


def fit_ridge(X, y, w=None, l2: float = 1.0) -> np.ndarray:
    """Weighted ridge with an unpenalised intercept; returns [1 + p] coefficients."""
    G, b = _gram(X, w, np.asarray(y, np.float64))
    pen = l2 * np.eye(len(G))
    pen[0, 0] = 0.0
    return np.linalg.solve(G + pen, b)


def fit_logistic(X, y, w=None, l2: float = 1.0, iters: int = 50, tol: float = 1e-6) -> np.ndarray:
    """Weighted L2-penalised logistic regression by Newton steps with step halving
    (deterministic; the penalty is on the sum, not the mean, so l2 = 1 is negligible for
    millions of rows). The intercept is not penalised."""
    y = np.asarray(y, np.float64)
    w = None if w is None else np.asarray(w, np.float64)
    wsum = len(y) if w is None else float(w.sum())
    ybar = float(y.mean() if w is None else (w * y).sum() / wsum)
    ybar = min(max(ybar, 1e-4), 1 - 1e-4)
    beta = np.zeros(X.shape[1] + 1)
    beta[0] = np.log(ybar / (1 - ybar))
    pen = l2 * np.eye(len(beta))
    pen[0, 0] = 0.0

    def loss(b):
        z = linear_predict(X, b)
        nll = np.logaddexp(0.0, z) - y * z
        return float(nll.sum() if w is None else (w * nll).sum()) + 0.5 * float(b @ pen @ b), z

    f, z = loss(beta)
    for _ in range(iters):
        p = sigmoid(z)
        s = np.maximum(p * (1 - p), 1e-10)
        G, g = _gram(X, s if w is None else s * w, (y - p) / s)      # Hessian and gradient
        step = np.linalg.solve(G + pen + 1e-8 * np.eye(len(beta)), g - pen @ beta)
        t = 1.0
        while True:
            f_new, z_new = loss(beta + t * step)
            if f_new <= f + 1e-12 * abs(f) or t < 1e-4:
                break
            t *= 0.5
        converged = f - f_new < tol * max(abs(f), 1.0)
        beta, f, z = beta + t * step, f_new, z_new
        if converged:
            break
    return beta


class Scaler:
    """Column z-scoring fitted on train."""

    def __init__(self, X):
        self.mu = X.mean(0, dtype=np.float64)
        sd = X.std(0, dtype=np.float64)
        self.sd = np.where(sd > 0, sd, 1.0)

    def __call__(self, X):
        return ((X - self.mu) / self.sd).astype(np.float32)


def sigmoid(z):
    from scipy.special import expit
    return expit(z)


# ------------------------------------------------------------------ the fixed boosted model

HGB = dict(learning_rate=0.1, max_iter=2000, max_leaf_nodes=63, min_samples_leaf=200,
           l2_regularization=1.0, max_features=0.8, early_stopping=True, n_iter_no_change=30,
           tol=0.0, scoring="loss")


def fit_hgb(Xtr, ytr, Xva, yva, task: str, seed: int):
    """One fixed configuration for every feature set; only the number of trees adapts (early
    stopping on the validation split, patience 30). Returns (model, best_iter)."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    cls = HistGradientBoostingClassifier if task == "occ" else HistGradientBoostingRegressor
    m = cls(**HGB, random_state=seed).fit(Xtr, ytr, X_val=Xva, y_val=yva)
    best = int(np.argmax(m.validation_score_))            # index 0 = before the first tree
    return m, max(best, 1)


def predict_hgb(m, X, best_iter: int, task: str) -> np.ndarray:
    """Prediction with the first best_iter trees (scikit-learn keeps the trees grown during
    the patience window; this drops them)."""
    if task == "occ":
        return next(islice(m.staged_predict_proba(X), best_iter - 1, None))[:, 1]
    return next(islice(m.staged_predict(X), best_iter - 1, None))


# ------------------------------------------------------------------ saving and scoring

def save(t: dict, p_occ, mu, family: str, variant: str, seed: int | None = None,
         split: str | None = None):
    """Clip to valid ranges and write a prediction file in the shared format."""
    p = None if p_occ is None else np.clip(np.asarray(p_occ, np.float64), 0.0, 1.0)
    m = None if mu is None else np.maximum(np.asarray(mu, np.float64), 0.0)
    return S.save_predictions(t, p, m, family=family, variant=variant, seed=seed, split=split)


# ------------------------------------------------------------------ the single test run

FROZEN = RESULTS / "frozen.json"
FROZEN_CODE = ["common.py", "models.py", "01_baselines.py", "04_linear.py", "05_lowrank.py",
               "06_n4_boosted.py", "08_test.py"]
SELECTED = ["regime_selected", "baseline_selected", "lowrank_selected", "hgb_selected"]


def _state() -> dict:
    import hashlib
    h = hashlib.sha256()
    for name in FROZEN_CODE:
        h.update((HERE / name).read_bytes())
    for p in sorted((ROOT / "src").glob("*.py")):
        h.update(p.read_bytes())
    return {"code_sha256": h.hexdigest(),
            "selected": {n: read_json(RESULTS / f"{n}.json") for n in SELECTED}}


def freeze(reason: str | None = None) -> None:
    """Record every selected setting and a hash of the prediction code before the test run
    (the same discipline as Role B). Afterwards the test scripts refuse to run if a setting
    changed; a code change needs a logged reason."""
    now = _state()
    if not FROZEN.exists():
        write_json(FROZEN, {**now, "prereg": PREREG, "frozen_at": time.strftime("%Y-%m-%d %H:%M"),
                            "refrozen": []})
        log("settings frozen for the test run")
        return
    old = read_json(FROZEN)
    if json.loads(json.dumps(old["selected"], default=float)) != \
            json.loads(json.dumps(now["selected"], default=float)):
        raise RuntimeError("selected settings changed after the freeze — not allowed")
    if old["code_sha256"] != now["code_sha256"]:
        if reason is None:
            raise RuntimeError("prediction code changed since the freeze; pass --refreeze 'why' "
                               "if no setting changed")
        old["refrozen"].append({"at": time.strftime("%Y-%m-%d %H:%M"), "reason": reason,
                                "code_sha256": now["code_sha256"]})
        old["code_sha256"] = now["code_sha256"]
        write_json(FROZEN, old)
        log(f"re-frozen: {reason}")


def require_frozen(split: str) -> None:
    """Called by every script before it touches a 2022 split."""
    if split == "val":
        return
    if not FROZEN.exists():
        raise RuntimeError("run 07_freeze.py before predicting the test year")
    if read_json(FROZEN)["code_sha256"] != _state()["code_sha256"] or \
            json.loads(json.dumps(read_json(FROZEN)["selected"])) != \
            json.loads(json.dumps(_state()["selected"], default=float)):
        raise RuntimeError("code or settings changed since the freeze (07_freeze.py --refreeze)")


def files(family: str, variant: str, horizon: int, split: str) -> list[Path]:
    """The prediction files of one model: its seed files if there are any, else the single
    unseeded file."""
    seeded = sorted(S.PRED_DIR.glob(f"{family}_{variant}__H{horizon}__{split}__s*.parquet"))
    return seeded or [S.pred_path(family, variant, horizon, split)]


HEADLINE = ("brier", "auroc", "auprc", "rmse")


_EVAL: dict = {}


def _evaluate_one(key: tuple) -> tuple:
    """Worker: the shared scorer's bootstrap for one (family, variant, horizon, split, season).
    Returns the county-mean of every metric in each replicate ("macro": {metric: [1 + B]},
    row 0 = full sample) and the full-sample value per county ("county": {metric: [159]})."""
    family, variant, horizon, split, season = key
    per, _, _, _ = S._evaluate(files(family, variant, horizon, split), None, None, S.N_BOOT, season)
    return key, {"macro": {k: S._macro(v) for k, v in per.items()},
                 "county": {k: v[0] for k, v in per.items() if v.ndim == 2}}


def warm(keys, procs: int = 6) -> None:
    """Evaluate many models in parallel and keep the results, so tables and contrasts that
    share a model resample it once. keys: (family, variant, horizon, split, season)."""
    todo = [k for k in dict.fromkeys(keys) if k not in _EVAL]
    if len(todo) < 4:
        return
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(procs) as pool:
        for i, (key, val) in enumerate(pool.imap_unordered(_evaluate_one, todo, chunksize=2)):
            _EVAL[key] = val
            if (i + 1) % 50 == 0:
                log(f"  evaluated {i + 1}/{len(todo)}")


def evaluate(family: str, variant: str, horizon: int, split: str, season: str | None = None) -> dict:
    key = (family, variant, horizon, split, season)
    if key not in _EVAL:
        _EVAL[key] = _evaluate_one(key)[1]
    return _EVAL[key]


def score_row(family: str, variant: str, horizon: int, split: str, season=None) -> dict:
    """One table row: the shared scorer's point estimates and 95 % block-bootstrap intervals
    (the same numbers as src.score.score, from the cached replicates)."""
    ev = evaluate(family, variant, horizon, split, season)
    row = {"family": family, "variant": variant, "horizon": horizon, "split": split,
           "season": season or "all", "seeds": len(files(family, variant, horizon, split))}
    for k in HEADLINE + ("ece", "bias"):
        if k in ev["macro"]:
            macro = ev["macro"][k]
            row[k] = macro[0]
            if k in HEADLINE:
                row[f"{k}_lo"], row[f"{k}_hi"] = np.nanpercentile(macro[1:], [2.5, 97.5])
    if "brier" in ev["county"]:
        row["worst_county_brier"] = float(np.nanmax(ev["county"]["brier"]))
    return row


def contrast(a: tuple, b: tuple, horizon: int, split: str, season=None) -> list[dict]:
    """Paired a − b for (family, variant) pairs, one row per headline metric — the same
    numbers as src.score.compare (same replicates, same p-value formula) — plus the relative
    change of Brier and squared error ("skill" of a against b) with its bootstrap interval."""
    import math
    pa = evaluate(*a, horizon, split, season)["macro"]
    pb = evaluate(*b, horizon, split, season)["macro"]
    rows = []
    for k in [k for k in HEADLINE if k in pa and k in pb]:
        ma, mb = pa[k], pb[k]
        diff = ma - mb
        se = float(np.std(diff[1:], ddof=1))
        lo, hi = np.percentile(diff[1:], [2.5, 97.5])
        r = {"a": "_".join(a), "b": "_".join(b), "horizon": horizon, "split": split,
             "season": season or "all", "metric": k, "value_a": ma[0], "value_b": mb[0],
             "diff": diff[0], "se": se, "ci_low": lo, "ci_high": hi,
             "p": math.erfc(abs(diff[0]) / se / math.sqrt(2)) if se > 0 else np.nan}
        if k in ("brier", "rmse"):
            if k == "rmse":                      # skill on squared error
                ma, mb = ma ** 2, mb ** 2
            skill = 1.0 - ma / mb
            r["skill"] = skill[0]
            r["skill_se"] = float(np.std(skill[1:], ddof=1))
            r["skill_lo"], r["skill_hi"] = np.percentile(skill[1:], [2.5, 97.5])
        rows.append(r)
    return rows


# ------------------------------------------------------------------ pre-registered contrasts
# Fixed before the test run and copied into results/frozen.json by 07_freeze.py.
# Primary metrics: Brier (occurrence) and RMSE (amount). Holm within each family.
PREREG = {
    "family1_n4": {
        "what": "N4 with the fixed boosted model: does local or global information help, and "
                "does each add to the other? Every horizon, all seasons pooled.",
        "contrasts": [[["hgb", "local"], ["hgb", "own"]], [["hgb", "global"], ["hgb", "own"]],
                      [["hgb", "both"], ["hgb", "local"]], [["hgb", "both"], ["hgb", "global"]]],
        "horizons": [1, 3, 6, 12, 24], "metrics": ["brier", "rmse"]},
    "family2_season": {
        "what": "N4 season hypothesis: the relative Brier gain (skill against own) of global "
                "is larger in JJA than in DJF, and that of local is larger in DJF than in JJA. "
                "Seasons are disjoint blocks of weeks, so the two skills are treated as "
                "independent: z = (skill_JJA − skill_DJF) / sqrt(se_JJA² + se_DJF²), two-sided.",
        "contrasts": [[["hgb", "local"], ["hgb", "own"]], [["hgb", "global"], ["hgb", "own"]]],
        "horizons": [1, 3, 6, 12, 24], "metrics": ["brier"]},
    "family3_linear": {
        "what": "Regime and low-rank models against the linear own-history control.",
        "contrasts": [[["glm", "regime"], ["glm", "own"]], [["moe", "regime"], ["glm", "own"]],
                      [["lowrank", "var"], ["glm", "own"]]],
        "horizons": [1, 3, 6, 12, 24], "metrics": ["brier", "rmse"]},
}
