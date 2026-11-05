"""Helpers shared by the Role B scripts (trees, random forest, tabular foundation models, N2).

Every script builds on the shared package — `src.data.tabular` for features, `src.score` for
prediction files and scoring — so nothing here preprocesses the data privately.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data                     # noqa: E402
from src.score import save_predictions   # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

# feature variants: the no-space control and the two spatial mechanisms
VARIANTS = {"own": None, "nearest": "nearest", "upwind": "upwind"}
SEEDS = (0, 1, 2)
MAX_TREES, PATIENCE, LR = 3000, 50, 0.05
THREADS = int(os.environ.get("B_THREADS", "6"))   # HTCondor jobs set it to request_cpus


def features(split: str, horizon: int, variant: str, **kw) -> dict:
    """tabular() for one of the three variants, as float32 numpy plus names."""
    t = data.tabular(split, horizon, nbr=VARIANTS[variant], **kw)
    t["Xn"] = t["X"].to_numpy(np.float32)
    return t


def lgbm_configs(n: int = 8, seed: int = 6740) -> list[dict]:
    """The fixed LightGBM search space, drawn once — every variant gets the same list."""
    rng = np.random.default_rng(seed)
    grid = {"num_leaves": [31, 63, 127, 255], "min_child_samples": [50, 200, 1000],
            "feature_fraction": [0.6, 0.8, 1.0], "lambda_l2": [0.0, 1.0, 10.0]}
    out, seen = [], set()
    while len(out) < n:
        c = {k: v[rng.integers(len(v))] for k, v in grid.items()}
        key = tuple(c.values())
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def lgbm_params(config: dict, task: str, seed: int) -> dict:
    return {"objective": "binary" if task == "occ" else "regression",
            "metric": "binary_logloss" if task == "occ" else "l2",
            "learning_rate": LR, "bagging_fraction": 0.8, "bagging_freq": 1,
            "seed": seed, "deterministic": True, "force_row_wise": True,
            "num_threads": THREADS, "verbose": -1, **config}


def fit_lgbm(Xtr, ytr, Xva, yva, config: dict, task: str, seed: int = 0,
             n_trees: int | None = None, record: bool = False):
    """Train with early stopping on val (or a fixed number of trees if n_trees is given).
    Returns (booster, prediction on Xva, best iteration, eval history)."""
    import lightgbm as lgb
    params = lgbm_params(config, task, seed)
    dtr = lgb.Dataset(Xtr, label=ytr.astype(np.float32), free_raw_data=False)
    dva = lgb.Dataset(Xva, label=yva.astype(np.float32), reference=dtr)
    hist: dict = {}
    callbacks = [lgb.record_evaluation(hist)] if record else []
    if n_trees is None:
        callbacks.append(lgb.early_stopping(PATIENCE, verbose=False))
        rounds = MAX_TREES
    else:
        rounds = n_trees
    sets, names = ([dtr, dva], ["train", "val"]) if record else ([dva], ["val"])
    booster = lgb.train(params, dtr, num_boost_round=rounds, valid_sets=sets,
                        valid_names=names, callbacks=callbacks)
    best = booster.best_iteration if n_trees is None and booster.best_iteration > 0 else rounds
    pred = booster.predict(Xva, num_iteration=best)
    return booster, pred, best, hist


def brier(p, y) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def rmse(mu, y) -> float:
    return float(np.sqrt(np.mean((np.asarray(mu, float) - np.asarray(y, float)) ** 2)))


def save(t: dict, p_occ, mu, family: str, variant: str, seed: int | None, split: str | None = None,
         allow_partial: bool = False):
    p = None if p_occ is None else np.clip(p_occ, 0, 1)
    m = None if mu is None else np.maximum(mu, 0.0)
    return save_predictions(t, p, m, family=family, variant=variant, seed=seed, split=split,
                            allow_partial=allow_partial)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, default=float))


def read_json(path: Path):
    return json.loads(path.read_text())


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __str__(self):
        return f"{time.time() - self.t0:6.0f}s"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ the single test run

FROZEN = RESULTS / "frozen.json"
SELECTED = ["lgbm_selected", "rf_selected", "tabicl_selected", "rq4_selected",
            "n2_lgbm_selected", "n2_tabicl_selected"]
# code that produces test predictions; the analysis script (08c) may change without it
FROZEN_CODE = ["common.py", "04_tfm_val.py", "06_cold_lgbm.py", "07_cold_tabicl.py",
               "08a_test_trees.py", "08b_test_tabicl.py"]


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
    """Record every selected setting and a hash of the prediction code before the test run.
    Afterwards, refuse to run if anything changed — unless re-frozen with a logged reason
    (e.g. a crash fix that does not touch any setting)."""
    now = _state()
    if not FROZEN.exists():
        write_json(FROZEN, {**now, "frozen_at": time.strftime("%Y-%m-%d %H:%M"), "refrozen": []})
        log("settings frozen for the test run")
        return
    old = read_json(FROZEN)
    if old["selected"] != now["selected"]:
        raise RuntimeError("selected settings changed after the test run started — not allowed")
    if old["code_sha256"] != now["code_sha256"]:
        if reason is None:
            raise RuntimeError("prediction code changed since the freeze; rerun with a reason "
                               "(python ... --refreeze 'why') if no setting changed")
        old["refrozen"].append({"at": time.strftime("%Y-%m-%d %H:%M"), "reason": reason,
                                "code_sha256": now["code_sha256"]})
        old["code_sha256"] = now["code_sha256"]
        write_json(FROZEN, old)
        log(f"re-frozen: {reason}")
