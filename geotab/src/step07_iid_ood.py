"""Phase D - leakage-safe IID and country-held-out evaluation."""
from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from common import DOMAIN, META, PROC, RESULTS, SEED, TARGET, save_csv
from features import build_features
from modeling import all_metrics, get_set, macro_country, per_country
from runners import RUNNERS

warnings.filterwarnings("ignore")
PRED = RESULTS / "preds"
PRED.mkdir(parents=True, exist_ok=True)


def save_preds(tag, countries, y, p):
    pd.DataFrame({DOMAIN: pd.Series(countries).astype("category"),
                  "y": np.asarray(y, dtype="int8"),
                  "p": np.asarray(p, dtype="float32")}
                 ).to_parquet(PRED / f"{tag}.parquet", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="LogisticRegression,LightGBM,CatBoost,FT-Transformer")
    ap.add_argument("--sets", default="X_core,X_context")
    ap.add_argument("--out", default="iid_ood_raw")
    ap.add_argument("--folds", default="all")
    ap.add_argument("--skip-iid", action="store_true")
    args = ap.parse_args()
    models = args.models.split(",")
    sets = args.sets.split(",")

    df = build_features(pd.read_parquet(PROC / "census_primary.parquet"))
    y = df[TARGET].values.astype(int)
    split = np.load(PROC / "iid_split.npy", allow_pickle=True)
    cf = pd.read_csv(META / "country_folds.csv")
    fold_of = dict(zip(cf[DOMAIN], cf["fold"]))
    eligible = set(cf.loc[cf.eligible_eval, DOMAIN])
    country = df[DOMAIN].values
    in_fold = np.array([fold_of.get(c, np.nan) for c in country], dtype=float)
    is_elig = np.isin(country, list(eligible))
    N_FOLDS = int(cf["fold"].max()) + 1

    rows = []
    for fset in sets:
        num, cat = get_set(fset)
        print(f"\n{'='*70}\n{fset}: {len(num)} numeric + {len(cat)} categorical\n{'='*70}")

        # ---------------------------------------------------------- IID -----
        tr, va, te = split == "train", split == "val", split == "test"
        for mname in (models if not args.skip_iid else []):
            t0 = time.time()
            print(f"\n[IID] {mname}")
            p = RUNNERS[mname](df[tr], df[va], df[te], y[tr], y[va], num, cat)
            dt = time.time() - t0
            tag = f"iid__{mname}__{fset}"
            save_preds(tag, country[te], y[te], p)
            pooled = all_metrics(y[te], p)
            pc = per_country(y[te], p, country[te])
            pc_el = pc[pc[DOMAIN].isin(eligible)]
            rec = {"experiment": "IID", "model": mname, "feature_set": fset,
                   "fold": -1, "fit_seconds": round(dt, 1),
                   **{f"pooled_{k}": v for k, v in pooled.items()},
                   **macro_country(pc_el)}
            rows.append(rec)
            print(f"    pooled AUROC {pooled['auroc']:.4f} | macro-country AUROC "
                  f"{rec.get('macro_auroc', float('nan')):.4f} | {dt:.0f}s")

        # ------------------------------------------------------ country OOD --
        want = (list(range(N_FOLDS)) if args.folds == "all"
                else [int(x) for x in args.folds.split(",")])
        for r in want:
            te_m = is_elig & (in_fold == r)
            va_m = is_elig & (in_fold == (r + 1) % N_FOLDS)
            tr_m = ~te_m & ~va_m               # remaining folds + non-eligible countries
            assert not set(country[tr_m]) & set(country[te_m])
            print(f"\n[OOD fold {r}] train {tr_m.sum():,} ({len(set(country[tr_m]))} countries) "
                  f"| val {va_m.sum():,} | test {te_m.sum():,} "
                  f"({len(set(country[te_m]))} countries)")
            for mname in models:
                t0 = time.time()
                print(f"  {mname}")
                p = RUNNERS[mname](df[tr_m], df[va_m], df[te_m],
                                   y[tr_m], y[va_m], num, cat)
                dt = time.time() - t0
                tag = f"ood_f{r}__{mname}__{fset}"
                save_preds(tag, country[te_m], y[te_m], p)
                pooled = all_metrics(y[te_m], p)
                pc = per_country(y[te_m], p, country[te_m])
                rec = {"experiment": "CountryOOD", "model": mname, "feature_set": fset,
                       "fold": r, "fit_seconds": round(dt, 1),
                       **{f"pooled_{k}": v for k, v in pooled.items()},
                       **macro_country(pc)}
                rows.append(rec)
                print(f"    pooled AUROC {pooled['auroc']:.4f} | macro-country AUROC "
                      f"{rec.get('macro_auroc', float('nan')):.4f} | {dt:.0f}s")
                save_csv(pd.DataFrame(rows), RESULTS / f"{args.out}.csv")

    res = pd.DataFrame(rows)
    save_csv(res, RESULTS / f"{args.out}.csv")
    print("\n=== SUMMARY ===")
    agg = (res.groupby(["feature_set", "model", "experiment"])
           .agg(macro_auroc=("macro_auroc", "mean"),
                macro_auprc=("macro_auprc", "mean"),
                macro_brier=("macro_brier", "mean"),
                macro_ece=("macro_ece", "mean"),
                worst_auroc=("worst_auroc", "mean"))
           .reset_index())
    print(agg.to_string(index=False))
    save_csv(agg, RESULTS / f"{args.out}_summary.csv")


if __name__ == "__main__":
    main()
