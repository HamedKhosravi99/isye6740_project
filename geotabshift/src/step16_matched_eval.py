"""Matched evaluation set.

The foundation-model track scores a seeded per-country subsample of each held-out
fold (inference on the full 700k-row census with a 32k-row context is not feasible
on this hardware).  To compare TFMs against the classical models on *identical
rows*, this refits the classical models per fold and predicts only that subsample.
"""
from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from common import DOMAIN, META, PROC, RESULTS, TARGET, save_csv
from features import build_features
from modeling import all_metrics, get_set, macro_country, per_country
from runners import RUNNERS
from tfm_data import eval_subsample

warnings.filterwarnings("ignore")
PRED = RESULTS / "preds_matched"
PRED.mkdir(parents=True, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="LogisticRegression,LightGBM,CatBoost")
    ap.add_argument("--fset", default="X_core")
    ap.add_argument("--eval-cap", type=int, default=400)
    ap.add_argument("--out", default="matched_eval")
    args = ap.parse_args()
    models = args.models.split(",")

    df = build_features(pd.read_parquet(PROC / "census_primary.parquet"))
    y = df[TARGET].values.astype(int)
    cf = pd.read_csv(META / "country_folds.csv")
    num, cat = get_set(args.fset)
    sub = eval_subsample(df, cf, cap=args.eval_cap)
    fold_of = dict(zip(cf[DOMAIN], cf["fold"]))
    N_FOLDS = int(cf["fold"].max()) + 1
    country = df[DOMAIN].values
    in_fold = np.array([fold_of.get(c, np.nan) for c in country], dtype=float)
    eligible = set(cf.loc[cf.eligible_eval, DOMAIN])
    is_elig = np.isin(country, list(eligible))

    rows = []
    for r in range(N_FOLDS):
        te_full = is_elig & (in_fold == r)
        te_m = np.zeros(len(df), bool); te_m[sub] = True
        te_m &= te_full
        va_m = is_elig & (in_fold == (r + 1) % N_FOLDS)
        tr_m = ~te_full & ~va_m
        print(f"[fold {r}] train {tr_m.sum():,} | matched test {te_m.sum():,}",
              flush=True)
        for mname in models:
            t0 = time.time()
            p = RUNNERS[mname](df[tr_m], df[va_m], df[te_m], y[tr_m], y[va_m], num, cat)
            dt = time.time() - t0
            pc = per_country(y[te_m], p, country[te_m])
            rows.append({"fold": r, "model": mname, "feature_set": args.fset,
                         "track": "classical_full_train", "n_train": int(tr_m.sum()),
                         "seconds": round(dt, 1), "n_test": int(te_m.sum()),
                         **macro_country(pc)})
            pd.DataFrame({DOMAIN: country[te_m], "y": y[te_m],
                          "p": p.astype("float32")}).to_parquet(
                PRED / f"matched_f{r}__{mname}__{args.fset}.parquet", index=False)
            print(f"    {mname:20s} macro-AUROC {rows[-1]['macro_auroc']:.4f} ({dt:.0f}s)",
                  flush=True)
            save_csv(pd.DataFrame(rows), RESULTS / f"{args.out}.csv")
    res = pd.DataFrame(rows)
    save_csv(res, RESULTS / f"{args.out}.csv")
    print("\n=== MATCHED-SET CLASSICAL BASELINES ===")
    print(res.groupby("model")[["macro_auroc", "macro_auprc", "macro_brier",
                                "macro_ece", "worst_auroc"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
