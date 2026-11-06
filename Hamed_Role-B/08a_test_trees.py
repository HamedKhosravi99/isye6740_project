"""Stage 6a — the single test run, trees part: LightGBM, random forest, RQ4, N2 (G-methods).

    python Hamed_Role-B/08a_test_trees.py [--refreeze "reason"]

Every model is refitted exactly as on validation (same configuration, seed and early-stopping
rule on val), then predicts the 2022 test once. Existing prediction files are kept, so a crash
resumes without refitting what is done; settings and code are checked against the freeze.
"""
from __future__ import annotations

import sys

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from common import (HERE, RESULTS, SEEDS, THREADS, VARIANTS, Timer, features, fit_lgbm, freeze,
                    log, read_json, save)
from src import data
from src.score import PRED_DIR

HORIZONS = (1, 3, 6, 12, 24)
G = __import__("06_cold_lgbm")


def done(family, variant, h, split, seed=None) -> bool:
    tail = "" if seed is None else f"__s{seed}"
    return (PRED_DIR / f"{family}_{variant}__H{h}__{split}{tail}.parquet").exists()


def lgbm_temporal(sel):
    for h in HORIZONS:
        for v in VARIANTS:
            if all(done("lgbm", v, h, s, seed) for s in ("test_common", "test") for seed in SEEDS):
                continue
            tr, va = features("train", h, v), features("val", h, v)
            te = features("test", h, v)
            common = np.isin(te["keys"]["origin_time"].to_numpy(),
                             data.raw()["time"][data.origins("test_common")].to_numpy())
            tc = {**te, "keys": te["keys"][common].reset_index(drop=True),
                  "y_total": te["y_total"][common], "y_occ": te["y_occ"][common],
                  "split": "test_common"}
            for seed in SEEDS:
                t = Timer()
                b_occ, _, it_o, _ = fit_lgbm(tr["Xn"], tr["y_occ"], va["Xn"], va["y_occ"],
                                             sel[v]["occ"]["config"], "occ", seed=seed)
                b_amt, _, it_a, _ = fit_lgbm(tr["Xn"], tr["y_total"], va["Xn"], va["y_total"],
                                             sel[v]["amount"]["config"], "amount", seed=seed)
                p = b_occ.predict(te["Xn"], num_iteration=it_o)
                mu = b_amt.predict(te["Xn"], num_iteration=it_a)
                save(te, p, mu, "lgbm", v, seed)
                save(tc, p[common], mu[common], "lgbm", v, seed)
                log(f"lgbm {v} H{h} s{seed} test ({t})")


def rf_temporal(sel):
    for h in HORIZONS:
        seeds = SEEDS if h == 6 else (0,)
        for v in VARIANTS:
            if all(done("rf", v, h, s, seed) for s in ("test_common", "test") for seed in seeds):
                continue
            tr, te = features("train", h, v), features("test", h, v)
            common = np.isin(te["keys"]["origin_time"].to_numpy(),
                             data.raw()["time"][data.origins("test_common")].to_numpy())
            tc = {**te, "keys": te["keys"][common].reset_index(drop=True),
                  "y_total": te["y_total"][common], "y_occ": te["y_occ"][common],
                  "split": "test_common"}
            for seed in seeds:
                t = Timer()
                kw = dict(n_estimators=200, max_samples=0.1, n_jobs=THREADS, random_state=seed)
                c = RandomForestClassifier(**kw, **sel[v]["occ"]["config"]).fit(tr["Xn"], tr["y_occ"])
                p = c.predict_proba(te["Xn"])[:, 1]
                del c
                r = RandomForestRegressor(**kw, **sel[v]["amount"]["config"]).fit(tr["Xn"], tr["y_total"])
                mu = r.predict(te["Xn"])
                del r
                save(te, p, mu, "rf", v, seed)
                save(tc, p[common], mu[common], "rf", v, seed)
                log(f"rf {v} H{h} s{seed} test ({t})")


def rq4():
    d = data.load("test_common", 6)
    for v in VARIANTS:
        if done("lgbm", v, 6, "spatial"):
            continue
        p = np.full(d["y_total"].shape, np.nan)
        mu = np.full(d["y_total"].shape, np.nan)
        for k in range(5):
            f = data.fold(k)
            te = features("test_common", 6, v, counties=f["test"], fold=k)
            n = len(d["origin_idx"])
            for task, out in (("occ", p), ("amount", mu)):
                b = lgb.Booster(model_file=str(HERE / "models" / f"rq4_{v}_f{k}_{task}.txt"))
                out[:, f["test"]] = b.predict(te["Xn"]).reshape(n, len(f["test"]))
        assert not np.isnan(p).any() and not np.isnan(mu).any()
        save(d, p, mu, "lgbm", v, None, split="spatial")
        log(f"rq4 lgbm {v} spatial file written")


def n2_lgbm():
    s = read_json(RESULTS / "n2_lgbm_selected.json")
    names = {"G0": "g0", "G1": "g1", "G1'": "g1p"}
    if all(done("lgbm", n, 6, f"cold{K}") for n in names.values() for K in (24, 72, 168)):
        return
    df = G.run("test", [24, 72, 168], settings=s)
    df.drop(columns=["origin"]).assign(origin=df["origin"].astype(int)).to_parquet(
        RESULTS / "n2_lgbm_test.parquet", index=False)
    for K in (24, 72, 168):
        d = data.load(f"cold{K}", 6)
        row = {o: i for i, o in enumerate(d["origin_idx"])}
        for method, name in names.items():
            g = df[(df["K"] == K) & (df["method"] == method)]
            P = np.full(d["y_total"].shape, np.nan)
            P[g["origin"].astype(int).map(row).to_numpy(), g["county"].to_numpy()] = g["p"].to_numpy()
            assert not np.isnan(P).any(), f"{method} K={K} incomplete"
            save(d, P, None, "lgbm", name, None, split=f"cold{K}")
    log("n2 lgbm cold files written")


def main():
    """--part lgbm | rf | rq4 | n2 (one HTCondor job each); no --part runs all four."""
    reason = sys.argv[sys.argv.index("--refreeze") + 1] if "--refreeze" in sys.argv else None
    part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "all"
    freeze(reason)
    t = Timer()
    if part in ("all", "lgbm"):
        lgbm_temporal(read_json(RESULTS / "lgbm_selected.json"))
    if part in ("all", "rf"):
        rf_sel = read_json(RESULTS / "rf_selected.json")
        rf_temporal({v: {task: {"config": c["config"]} for task, c in rf_sel[v].items()}
                     for v in rf_sel})
    if part in ("all", "rq4"):
        rq4()
    if part in ("all", "n2"):
        n2_lgbm()
    log(f"trees part {part} done ({t})")


if __name__ == "__main__":
    main()
