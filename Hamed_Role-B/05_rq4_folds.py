"""Stage 5 — RQ4 spatial hold-out models (validation side only; test predictions in Stage 6).

    python Hamed_Role-B/05_rq4_folds.py

For each fold k and variant: choose among the 3 best Stage 1 configurations using validation
× fold k's training counties only (Stage 1 saw every county's validation labels, so its choice
cannot be reused for a fold), train on train × training counties with early stopping on val ×
training counties, and save the model. The saved occurrence models are also N2's G0.

Held-out counties' labels are never used; their inputs are (the shared RQ4 protocol).
Writes models/rq4_{variant}_f{k}_{task}.txt and results/rq4_selected.json.
"""
from __future__ import annotations

import pandas as pd

from common import (HERE, RESULTS, VARIANTS, Timer, brier, features, fit_lgbm, log, rmse,
                    write_json)
from src.data import fold

MODELS = HERE / "models"
MODELS.mkdir(exist_ok=True)
H = 6
TOP = 3


def main():
    tuning = pd.read_csv(RESULTS / "lgbm_tuning.csv")
    selected = {}
    for k in range(5):
        cty = fold(k)["train"]
        for v in VARIANTS:
            tr = features("train", H, v, counties=cty, fold=k)
            va = features("val", H, v, counties=cty, fold=k)
            for task, ycol, metric in (("occ", "y_occ", brier), ("amount", "y_total", rmse)):
                cands = tuning.query("variant == @v and task == @task").nsmallest(TOP, "val_metric")
                best = None
                for _, c in cands.iterrows():
                    cfg = {"num_leaves": int(c["num_leaves"]),
                           "min_child_samples": int(c["min_child_samples"]),
                           "feature_fraction": float(c["feature_fraction"]),
                           "lambda_l2": float(c["lambda_l2"])}
                    t = Timer()
                    booster, pred, it, _ = fit_lgbm(tr["Xn"], tr[ycol], va["Xn"], va[ycol],
                                                    cfg, task)
                    score = metric(pred, va[ycol])
                    log(f"fold {k} {v:8s} {task:6s} cfg {int(c['config'])}: {score:.5f} "
                        f"({it} trees, {t})")
                    if best is None or score < best[0]:
                        best = (score, int(c["config"]), cfg, it, booster)
                best[4].save_model(str(MODELS / f"rq4_{v}_f{k}_{task}.txt"), num_iteration=best[3])
                selected.setdefault(str(k), {}).setdefault(v, {})[task] = {
                    "config_id": best[1], "config": best[2], "trees": best[3],
                    "val_metric": best[0]}
                write_json(RESULTS / "rq4_selected.json", selected)
    log("done")


if __name__ == "__main__":
    main()
