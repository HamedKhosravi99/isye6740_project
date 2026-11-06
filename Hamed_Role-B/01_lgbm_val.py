"""Stage 1a — LightGBM with and without spatial information, tuned on validation (H = 6).

    python Hamed_Role-B/01_lgbm_val.py

1. Same 8 configurations for every variant (own / + nearest / + upwind), early stopping on val:
   classifier for p_occ (selected on val Brier), regressor for mu_total (selected on val RMSE).
2. The selected configuration with 3 seeds for every variant → val prediction files.
3. The own control and the best with-space variant at H = 1, 3, 12, 24 (seed 0).
4. Paired comparisons on val with the shared scorer.

Writes results/lgbm_tuning.csv, results/lgbm_selected.json, results/lgbm_val_*.csv. Validation
only — the test year is touched once, by the final script.
"""
from __future__ import annotations

import pandas as pd

from common import (RESULTS, SEEDS, VARIANTS, Timer, brier, features, fit_lgbm, lgbm_configs,
                    log, rmse, save, write_json)
from src.score import compare, score

H = 6
TASKS = {"occ": ("y_occ", brier), "amount": ("y_total", rmse)}


def tune():
    path = RESULTS / "lgbm_tuning.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    rows = done.to_dict("records")
    for variant in VARIANTS:
        tr, va = features("train", H, variant), features("val", H, variant)
        for i, cfg in enumerate(lgbm_configs()):
            for task, (ycol, metric) in TASKS.items():
                if any(r["variant"] == variant and r["config"] == i and r["task"] == task
                       for r in rows):
                    continue
                t = Timer()
                _, pred, best, _ = fit_lgbm(tr["Xn"], tr[ycol], va["Xn"], va[ycol], cfg, task)
                rows.append({"variant": variant, "config": i, "task": task, **cfg,
                             "best_iter": best, "val_metric": metric(pred, va[ycol])})
                log(f"tune {variant:8s} cfg {i} {task:6s} iters {best:5d} "
                    f"val {rows[-1]['val_metric']:.5f}  ({t})")
                pd.DataFrame(rows).to_csv(path, index=False)
        del tr, va
    return pd.DataFrame(rows)


def select(tuning: pd.DataFrame) -> dict:
    sel = {}
    for (variant, task), g in tuning.groupby(["variant", "task"]):
        best = g.loc[g["val_metric"].idxmin()]
        cfg = {k: (int(best[k]) if k in ("num_leaves", "min_child_samples") else float(best[k]))
               for k in ("num_leaves", "min_child_samples", "feature_fraction", "lambda_l2")}
        sel.setdefault(variant, {})[task] = {"config_id": int(best["config"]), "config": cfg,
                                             "best_iter": int(best["best_iter"]),
                                             "val_metric": float(best["val_metric"])}
    write_json(RESULTS / "lgbm_selected.json", sel)
    return sel


def predict_val(sel: dict, variant: str, horizon: int, seeds) -> list:
    tr, va = features("train", horizon, variant), features("val", horizon, variant)
    paths = []
    for seed in seeds:
        t = Timer()
        out = {}
        for task, (ycol, _) in TASKS.items():
            c = sel[variant][task]
            _, out[task], best, _ = fit_lgbm(tr["Xn"], tr[ycol], va["Xn"], va[ycol],
                                             c["config"], task, seed=seed)
        paths.append(save(va, out["occ"], out["amount"], "lgbm", variant, seed))
        log(f"val file {paths[-1].name} ({t})")
    return paths


def main():
    sel = select(tune())
    files = {v: predict_val(sel, v, H, SEEDS) for v in VARIANTS}

    rows, cmp_rows = [], []
    for v, paths in files.items():
        s = score(paths)
        rows.append({"variant": v, **s.summary["value"].to_dict(),
                     **{f"{k}_sd": x for k, x in s.summary["seed_sd"].to_dict().items()}})
    pd.DataFrame(rows).to_csv(RESULTS / "lgbm_val_scores_H6.csv", index=False)
    for a, b in (("nearest", "own"), ("upwind", "own"), ("upwind", "nearest")):
        c = compare(files[a], files[b]).drop(columns="use")
        c.insert(0, "contrast", f"{a} - {b}")
        cmp_rows.append(c.reset_index())
    pd.concat(cmp_rows).to_csv(RESULTS / "lgbm_val_compare_H6.csv", index=False)
    log("H = 6 done:\n" + pd.DataFrame(rows).set_index("variant")[
        ["rmse", "auroc", "auprc", "brier"]].to_string(float_format=lambda x: f"{x:.4f}"))

    # horizons: the control and the best with-space variant, on val Brier at H = 6
    scores = pd.DataFrame(rows).set_index("variant")
    best_space = scores.loc[["nearest", "upwind"], "brier"].idxmin()
    write_json(RESULTS / "lgbm_headline.json", {"control": "own", "best_space": best_space})
    hrows = []
    for h in (1, 3, 12, 24):
        hf = {v: predict_val(sel, v, h, (0,)) for v in ("own", best_space)}
        c = compare(hf[best_space], hf["own"]).drop(columns="use").reset_index()
        c.insert(0, "horizon", h)
        hrows.append(c)
    pd.concat(hrows).to_csv(RESULTS / "lgbm_val_compare_horizons.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
