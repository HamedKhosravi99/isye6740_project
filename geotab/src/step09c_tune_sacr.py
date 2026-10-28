"""Tune SACR's domain breadth R and similarity weight lambda.

Tuning uses **validation-fold countries only**; no test-fold country is touched,
so the selected values are frozen before any reported result is computed.
"""
from __future__ import annotations

import argparse
import itertools
import time
import warnings

import numpy as np
import pandas as pd

from common import DOMAIN, META, RESULTS, ROOT, SEED, save_csv, save_json
from modeling import DenseEncoder, all_metrics
from tfm import ctx_sacr, predict
from tfm_data import eval_subsample, load_all, make_views

warnings.filterwarnings("ignore")

R_GRID = [3, 5, 10, 25]
LAM_GRID = [0.3, 0.5, 0.7]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="TabPFN")
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--folds", default="0,1")
    ap.add_argument("--eval-cap", type=int, default=200)
    args = ap.parse_args()
    folds = [int(f) for f in args.folds.split(",")]

    df, cf, num, cat = load_all("X_core")
    sub = eval_subsample(df, cf, cap=args.eval_cap)
    fold_of = dict(zip(cf[DOMAIN], cf["fold"]))
    N_FOLDS = int(cf["fold"].max()) + 1
    country = df[DOMAIN].values
    in_fold = np.array([fold_of.get(c, np.nan) for c in country], dtype=float)
    eligible = set(cf.loc[cf.eligible_eval, DOMAIN])
    is_elig = np.isin(country, list(eligible))
    D = pd.read_csv(RESULTS / "country_distance_combined.csv", index_col=0)

    rows = []
    for r in folds:
        val_f = (r + 1) % N_FOLDS
        # the VALIDATION fold is the pseudo-target here; the test fold stays unseen
        te_m = np.zeros(len(df), bool); te_m[sub] = True
        te_m &= is_elig & (in_fold == val_f)
        tr_m = ~(is_elig & (in_fold == val_f)) & ~(is_elig & (in_fold == r))
        enc = DenseEncoder(num, cat).fit(df[tr_m])
        src = make_views(df, num, cat, tr_m, enc)
        tgt_all = make_views(df, num, cat, te_m, enc)
        src_countries = sorted(set(src["country"]))
        print(f"[tune fold {r}] pseudo-target = validation fold {val_f}: "
              f"{len(tgt_all['y']):,} rows / {len(set(tgt_all['country']))} countries",
              flush=True)
        rng = np.random.default_rng(SEED + r)
        for R, lam in itertools.product(R_GRID, LAM_GRID):
            t0 = time.time()
            aucs = []
            for t in sorted(set(tgt_all["country"])):
                tm = tgt_all["country"] == t
                tgt = {"Zobs": tgt_all["Zobs"][tm], "M": tgt_all["M"][tm]}
                rank = np.array([c for c in D.loc[t, src_countries].sort_values().index])
                idx = ctx_sacr(src, args.budget, rng, tgt=tgt, country_rank=rank,
                               R=R, lam=lam)
                if len(np.unique(src["y"][idx])) < 2:
                    continue
                try:
                    p = predict(args.model, src["Z"][idx], src["y"][idx],
                                tgt_all["Z"][tm], n_estimators=1)
                except Exception as e:
                    print(f"    fail {type(e).__name__}", flush=True)
                    continue
                m = all_metrics(tgt_all["y"][tm], p)
                if np.isfinite(m["auroc"]):
                    aucs.append(m["auroc"])
            rows.append({"fold": r, "R": R, "lam": lam, "n_countries": len(aucs),
                         "macro_auroc": float(np.mean(aucs)) if aucs else np.nan,
                         "seconds": round(time.time() - t0, 1)})
            print(f"    R={R:3d} lam={lam:.1f}  macro-AUROC "
                  f"{rows[-1]['macro_auroc']:.4f}  ({rows[-1]['seconds']:.0f}s)",
                  flush=True)
            save_csv(pd.DataFrame(rows), RESULTS / "sacr_tuning.csv")

    res = pd.DataFrame(rows)
    save_csv(res, RESULTS / "sacr_tuning.csv")
    agg = res.groupby(["R", "lam"])["macro_auroc"].mean().reset_index()
    best = agg.loc[agg["macro_auroc"].idxmax()]
    print("\n=== SACR TUNING (validation countries only) ===")
    print(agg.pivot(index="R", columns="lam", values="macro_auroc").round(4).to_string())
    print(f"\nselected: R={int(best['R'])}  lambda={best['lam']}  "
          f"(val macro-AUROC {best['macro_auroc']:.4f})")
    save_json({"R": int(best["R"]), "lam": float(best["lam"]),
               "selection": "mean macro-country AUROC over validation-fold countries",
               "grid_R": R_GRID, "grid_lambda": LAM_GRID,
               "tuning_model": args.model, "budget": args.budget},
              ROOT / "configs" / "sacr.json")


if __name__ == "__main__":
    main()
