"""Stage 1b — random forest with and without spatial information, tuned on validation (H = 6).

    python Hamed_Role-B/02_rf_val.py

Same four configurations for every variant — max_features {sqrt, 0.3} × min_samples_leaf
{20, 100}; 200 trees, each on a 10 % bootstrap sample (≈ 200 k rows), which bounds memory and
time. Classifier for p_occ (selected on val Brier), regressor for mu_total (selected on val
RMSE); then 3 seeds of the selected configuration per variant at H = 6, every variant at
H = 1, 3, 12, 24 (seed 0), and paired comparisons on val. Validation only.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from common import (RESULTS, SEEDS, THREADS, VARIANTS, Timer, brier, features, log, rmse, save,
                    write_json)
from src.score import compare, score

H = 6
N_TREES, MAX_SAMPLES = 200, 0.1
CONFIGS = [{"max_features": f, "min_samples_leaf": leaf}
           for f, leaf in itertools.product(["sqrt", 0.3], [20, 100])]


def fit(Xtr, ytr, Xva, cfg: dict, task: str, seed: int):
    cls = RandomForestClassifier if task == "occ" else RandomForestRegressor
    m = cls(n_estimators=N_TREES, max_samples=MAX_SAMPLES, n_jobs=THREADS, random_state=seed,
            **cfg)
    m.fit(Xtr, ytr)
    pred = m.predict_proba(Xva)[:, 1] if task == "occ" else m.predict(Xva)
    return m, pred


def main():
    path = RESULTS / "rf_tuning.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    for variant in VARIANTS:
        tr, va = features("train", H, variant), features("val", H, variant)
        for i, cfg in enumerate(CONFIGS):
            for task, ycol, metric in (("occ", "y_occ", brier), ("amount", "y_total", rmse)):
                if any(r["variant"] == variant and r["config"] == i and r["task"] == task
                       for r in rows):
                    continue
                t = Timer()
                _, pred = fit(tr["Xn"], tr[ycol], va["Xn"], cfg, task, seed=0)
                rows.append({"variant": variant, "config": i, "task": task,
                             "max_features": str(cfg["max_features"]),
                             "min_samples_leaf": cfg["min_samples_leaf"],
                             "val_metric": metric(pred, va[ycol])})
                log(f"rf {variant:8s} cfg {i} {task:6s} val {rows[-1]['val_metric']:.5f} ({t})")
                pd.DataFrame(rows).to_csv(path, index=False)
    tuning = pd.DataFrame(rows)

    sel = {}
    for (variant, task), g in tuning.groupby(["variant", "task"]):
        i = int(g.loc[g["val_metric"].idxmin(), "config"])
        sel.setdefault(variant, {})[task] = {"config_id": i, "config": CONFIGS[i]}
    write_json(RESULTS / "rf_selected.json", sel)

    files = {}
    for variant in VARIANTS:
        tr, va = features("train", H, variant), features("val", H, variant)
        files[variant] = []
        for seed in SEEDS:
            t = Timer()
            _, p = fit(tr["Xn"], tr["y_occ"], va["Xn"], sel[variant]["occ"]["config"], "occ", seed)
            _, mu = fit(tr["Xn"], tr["y_total"], va["Xn"], sel[variant]["amount"]["config"],
                        "amount", seed)
            files[variant].append(save(va, p, mu, "rf", variant, seed))
            log(f"val file {files[variant][-1].name} ({t})")

    for h in (1, 3, 12, 24):
        for variant in VARIANTS:
            tr, va = features("train", h, variant), features("val", h, variant)
            t = Timer()
            _, p = fit(tr["Xn"], tr["y_occ"], va["Xn"], sel[variant]["occ"]["config"], "occ", 0)
            _, mu = fit(tr["Xn"], tr["y_total"], va["Xn"], sel[variant]["amount"]["config"],
                        "amount", 0)
            log(f"val file {save(va, p, mu, 'rf', variant, 0).name} ({t})")

    rows = []
    for v, paths in files.items():
        s = score(paths)
        rows.append({"variant": v, **s.summary["value"].to_dict()})
    pd.DataFrame(rows).to_csv(RESULTS / "rf_val_scores_H6.csv", index=False)
    cmp_rows = []
    for a, b in (("nearest", "own"), ("upwind", "own"), ("upwind", "nearest")):
        c = compare(files[a], files[b]).drop(columns="use").reset_index()
        c.insert(0, "contrast", f"{a} - {b}")
        cmp_rows.append(c)
    pd.concat(cmp_rows).to_csv(RESULTS / "rf_val_compare_H6.csv", index=False)
    log("done:\n" + pd.DataFrame(rows).set_index("variant")[
        ["rmse", "auroc", "auprc", "brier"]].to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
