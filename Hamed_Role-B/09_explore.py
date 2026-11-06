"""Stage 7 — Role B's explore menu: XGBoost, CatBoost, quantile LightGBM, NGBoost (H = 6).

    python Hamed_Role-B/09_explore.py xgb | cat | qlgbm | ngb     # one HTCondor job each
    python Hamed_Role-B/09_explore.py analysis                    # after all four

Explore models (universal settings: one seed). Same protocol as the core models, inside one job:
tune on validation (a small grid, identical for both variants, early stopping on val), write the
selection and a freeze record with a hash of this file, then predict the 2022 test once.
Variants: own (the no-space control) and + nearest. Added after the core test run; nothing here
is chosen by looking at test results, and they stay outside the pre-registered Holm families.

  xgb    XGBoost hist, classifier + squared-error regressor → shared prediction files
  cat    CatBoost, the same → shared prediction files (training rows at stride 2)
  qlgbm  LightGBM, quantile objective at α = 0.1 / 0.5 / 0.9 (the selected Stage 1 configuration)
         → 80 % intervals; pinball loss and coverage (no p_occ / mean, so not in the shared format)
  ngb    NGBoost, Normal distribution on log1p(6-h total), so P(total > 1 mm), the mean and any
         quantile follow from the predictive distribution → shared files and quantile metrics
"""
from __future__ import annotations

import hashlib
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import norm

from common import (HERE, RESULTS, THREADS, Timer, brier, features, fit_lgbm, log, read_json,
                    rmse, save, write_json)
from src.score import PRED_DIR, compare, score

H = 6
VARIANTS = ("own", "nearest")
QUANTILES = (0.1, 0.5, 0.9)
THR = H / 6.0


def frozen(family: str, selected: dict) -> None:
    h = hashlib.sha256((HERE / "09_explore.py").read_bytes()).hexdigest()
    write_json(RESULTS / f"explore_frozen_{family}.json",
               {"family": family, "selected": selected, "code_sha256": h,
                "frozen_at": time.strftime("%Y-%m-%d %H:%M")})


# ------------------------------------------------------------------ XGBoost / CatBoost

def fit_xgb(Xtr, ytr, Xva, yva, cfg, task):
    import xgboost as xgb
    cls = xgb.XGBClassifier if task == "occ" else xgb.XGBRegressor
    m = cls(tree_method="hist", n_estimators=3000, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, early_stopping_rounds=50, n_jobs=THREADS, random_state=0,
            eval_metric="logloss" if task == "occ" else "rmse", **cfg)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m


def fit_cat(Xtr, ytr, Xva, yva, cfg, task):
    from catboost import CatBoostClassifier, CatBoostRegressor
    cls = CatBoostClassifier if task == "occ" else CatBoostRegressor
    m = cls(iterations=3000, learning_rate=0.08, early_stopping_rounds=50, thread_count=THREADS,
            random_seed=0, verbose=0, **cfg)
    m.fit(Xtr, ytr, eval_set=(Xva, yva))
    return m


GRIDS = {"xgb": [{"max_depth": d, "min_child_weight": w} for d in (6, 10) for w in (10, 100)],
         "cat": [{"depth": d, "l2_leaf_reg": r} for d in (6, 8) for r in (3.0, 10.0)]}
FITTERS = {"xgb": fit_xgb, "cat": fit_cat}


def predict(m, X, task):
    return m.predict_proba(X)[:, 1] if task == "occ" else m.predict(X)


def run_boosting(family: str):
    stride = 2 if family == "cat" else 1
    rows, sel = [], {}
    for v in VARIANTS:
        tr = features("train", H, v, stride=stride)
        va = features("val", H, v)
        best = {}
        for i, cfg in enumerate(GRIDS[family]):
            for task, ycol, metric in (("occ", "y_occ", brier), ("amount", "y_total", rmse)):
                t = Timer()
                m = FITTERS[family](tr["Xn"], tr[ycol], va["Xn"], va[ycol], cfg, task)
                s = metric(predict(m, va["Xn"], task), va[ycol])
                rows.append({"family": family, "variant": v, "config": i, "task": task, **cfg,
                             "val_metric": s})
                log(f"{family} {v} cfg {i} {task}: val {s:.5f} ({t})")
                if task not in best or s < best[task][0]:
                    best[task] = (s, cfg, m)
        sel[v] = {task: {"config": b[1], "val_metric": b[0]} for task, b in best.items()}
        save(va, predict(best["occ"][2], va["Xn"], "occ"),
             predict(best["amount"][2], va["Xn"], "amount"), family, v, 0)
        sel[v]["_models"] = best            # kept in memory for the test step
    pd.DataFrame(rows).to_csv(RESULTS / f"explore_{family}_tuning.csv", index=False)
    frozen(family, {v: {k: x for k, x in s.items() if k != "_models"} for v, s in sel.items()})
    for v in VARIANTS:                      # the single test prediction, after the freeze
        te = features("test_common", H, v)
        m = sel[v]["_models"]
        save(te, predict(m["occ"][2], te["Xn"], "occ"), predict(m["amount"][2], te["Xn"], "amount"),
             family, v, 0)
        log(f"{family} {v} test_common written")


# ------------------------------------------------------------------ quantile LightGBM

def pinball(q, y, a):
    d = np.asarray(y, float) - np.asarray(q, float)
    return float(np.mean(np.maximum(a * d, (a - 1) * d)))


def quantile_metrics(Q: dict, y, n_cty: int = 159) -> dict:
    """Per county, then averaged: pinball loss per α, coverage and width of [q0.1, q0.9]."""
    y = np.asarray(y, float).reshape(-1, n_cty)
    q = {a: np.asarray(v, float).reshape(-1, n_cty) for a, v in Q.items()}
    out = {f"pinball_{a}": float(np.mean([pinball(q[a][:, c], y[:, c], a) for c in range(n_cty)]))
           for a in QUANTILES}
    inside = (y >= q[0.1]) & (y <= q[0.9])
    out["coverage_80"] = float(inside.mean(0).mean())
    out["width_80_mm"] = float((q[0.9] - q[0.1]).mean(0).mean())
    out["coverage_80_wet"] = float(np.nanmean(np.where(y > THR, inside, np.nan)))
    return out


def run_qlgbm():
    sel = read_json(RESULTS / "lgbm_selected.json")
    rows, store = [], {}
    for v in VARIANTS:
        tr, va, te = features("train", H, v), features("val", H, v), features("test_common", H, v)
        Qv, Qt = {}, {}
        for a in QUANTILES:
            t = Timer()
            cfg = dict(sel[v]["amount"]["config"])
            b, pv, it, _ = fit_lgbm(tr["Xn"], tr["y_total"], va["Xn"], va["y_total"],
                                    {**cfg, "objective": "quantile", "alpha": a, "metric": "quantile"},
                                    "amount")
            Qv[a] = np.maximum(pv, 0)
            Qt[a] = np.maximum(b.predict(te["Xn"], num_iteration=it), 0)
            log(f"qlgbm {v} α={a}: {it} trees ({t})")
        rows.append({"variant": v, "split": "val", **quantile_metrics(Qv, va["y_total"])})
        store[v] = (Qt, te)
    frozen("qlgbm", {"config": "the Stage 1 amount configuration per variant", "alphas": QUANTILES})
    for v, (Qt, te) in store.items():       # test metrics computed only after the freeze
        rows.append({"variant": v, "split": "test_common", **quantile_metrics(Qt, te["y_total"])})
        pd.DataFrame({"origin_time": te["keys"]["origin_time"], "county_id": te["keys"]["county_id"],
                      **{f"q{a}": Qt[a] for a in QUANTILES}, "y_total": te["y_total"]}).to_parquet(
            RESULTS / f"explore_qlgbm_{v}_test_common.parquet", index=False)
    pd.DataFrame(rows).to_csv(RESULTS / "explore_qlgbm_metrics.csv", index=False)


# ------------------------------------------------------------------ NGBoost

def ngb_outputs(dist_params):
    """From Normal(μ, σ) on log1p(total): P(total > 1 mm), the mean total, quantiles."""
    mu, sd = dist_params["loc"], dist_params["scale"]
    p_occ = 1.0 - norm.cdf((np.log1p(THR) - mu) / sd)
    z, w = np.polynomial.hermite_e.hermegauss(32)               # E[max(expm1(Z), 0)]
    vals = np.maximum(np.expm1(mu[:, None] + sd[:, None] * z[None, :]), 0.0)
    mean = (vals * w[None, :]).sum(1) / w.sum()
    Q = {a: np.maximum(np.expm1(mu + sd * norm.ppf(a)), 0.0) for a in QUANTILES}
    return p_occ, mean, Q


def run_ngb():
    from ngboost import NGBRegressor
    from ngboost.distns import Normal
    from sklearn.tree import DecisionTreeRegressor
    rows, models = [], {}
    rng = np.random.default_rng(0)
    for v in VARIANTS:
        tr, va = features("train", H, v), features("val", H, v)
        sub = np.sort(rng.choice(len(tr["Xn"]), 400_000, replace=False))   # NGBoost is single-threaded
        vs = np.sort(rng.choice(len(va["Xn"]), 50_000, replace=False))
        t = Timer()
        m = NGBRegressor(Dist=Normal, n_estimators=1500, learning_rate=0.05, minibatch_frac=0.5,
                         Base=DecisionTreeRegressor(max_depth=5, min_samples_leaf=200),
                         random_state=0, verbose=False)
        m.fit(tr["Xn"][sub], np.log1p(tr["y_total"][sub]), X_val=va["Xn"][vs],
              Y_val=np.log1p(va["y_total"][vs]), early_stopping_rounds=50)
        p, mu, Q = ngb_outputs(m.pred_dist(va["Xn"], max_iter=m.best_val_loss_itr).params)
        save(va, p, mu, "ngb", v, 0)
        rows.append({"variant": v, "split": "val", "trees": m.best_val_loss_itr,
                     "brier": brier(p, va["y_occ"]), "rmse": rmse(mu, va["y_total"]),
                     **quantile_metrics(Q, va["y_total"])})
        models[v] = m
        log(f"ngb {v}: {m.best_val_loss_itr} iterations ({t})")
    frozen("ngb", {"dist": "Normal on log1p(total)", "n_estimators": 1500, "lr": 0.05,
                   "base": "tree depth 5, leaf 200", "train_rows": 400_000})
    for v, m in models.items():
        te = features("test_common", H, v)
        p, mu, Q = ngb_outputs(m.pred_dist(te["Xn"], max_iter=m.best_val_loss_itr).params)
        save(te, p, mu, "ngb", v, 0)
        rows.append({"variant": v, "split": "test_common", "brier": brier(p, te["y_occ"]),
                     "rmse": rmse(mu, te["y_total"]), **quantile_metrics(Q, te["y_total"])})
    pd.DataFrame(rows).to_csv(RESULTS / "explore_ngb_metrics.csv", index=False)


# ------------------------------------------------------------------ analysis

def analysis():
    rows, cmp = [], []
    for fam in ("lgbm", "xgb", "cat", "ngb"):
        for v in VARIANTS:
            pattern = f"{fam}_{v}__H{H}__test_common__s0.parquet"
            f = PRED_DIR / pattern
            if f.exists():
                rows.append({"model": fam, "variant": v, **score(f, n_boot=200).summary["value"].to_dict()})
        a, b = (PRED_DIR / f"{fam}_{x}__H{H}__test_common__s0.parquet" for x in ("nearest", "own"))
        if a.exists() and b.exists():
            c = compare(a, b).drop(columns="use").reset_index()
            c.insert(0, "model", fam)
            cmp.append(c)
    scores = pd.DataFrame(rows)
    comp = pd.concat(cmp)
    scores.to_csv(RESULTS / "explore_test_scores.csv", index=False)
    comp.to_csv(RESULTS / "explore_test_compare.csv", index=False)
    q = pd.concat([pd.read_csv(RESULTS / f"explore_{m}_metrics.csv").assign(model=m)
                   for m in ("qlgbm", "ngb") if (RESULTS / f"explore_{m}_metrics.csv").exists()])
    lines = ["# Role B explore models — test results (2022, seed 0, exploratory)", "",
             "Not pre-registered and outside the Holm families. lgbm = the core model, seed 0, "
             "for reference.", "", "## Scores on test_common (6 h)", "",
             scores[["model", "variant", "brier", "auroc", "auprc", "rmse"]].to_markdown(
                 index=False, floatfmt=".4f"), "", "## + nearest − own", "",
             comp[comp["metric"].isin(["brier", "rmse", "auroc"])][
                 ["model", "metric", "a", "b", "diff", "ci_low", "ci_high", "p"]].to_markdown(
                 index=False, floatfmt=".4f"), "", "## Probabilistic: 80 % intervals and pinball loss", "",
             q.to_markdown(index=False, floatfmt=".4f"), ""]
    (RESULTS / "EXPLORE_RESULTS.md").write_text("\n".join(lines))
    log("explore analysis done")


if __name__ == "__main__":
    what = sys.argv[1]
    {"xgb": lambda: run_boosting("xgb"), "cat": lambda: run_boosting("cat"),
     "qlgbm": run_qlgbm, "ngb": run_ngb, "analysis": analysis}[what]()
