"""SACR-I (inductive) vs SACR-T (transductive), plan section 4.22.

SACR-T estimates the target profile from the unlabeled target-country batch.
SACR-I never looks at a target batch: context prototypes are built from source
data alone and each query is routed to a prototype using only its own row.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

from common import DOMAIN, META, RESULTS, ROOT, SEED, save_csv
from modeling import DenseEncoder, all_metrics, macro_country, per_country
from tfm import CONTEXT_METHODS, ctx_sacr, predict
from tfm_data import eval_subsample, load_all, make_views

_SACR_CFG = ROOT / "configs" / "sacr.json"
SACR_TUNED = (json.load(open(_SACR_CFG)) if _SACR_CFG.exists()
              else {"R": 5, "lam": 0.6})

warnings.filterwarnings("ignore")

N_PROTOTYPES = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="TabPFN")
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--eval-cap", type=int, default=500)
    ap.add_argument("--out", default="sacr_variants")
    args = ap.parse_args()
    models = args.models.split(",")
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
        te_m = np.zeros(len(df), bool); te_m[sub] = True
        te_m &= is_elig & (in_fold == r)
        va_m = is_elig & (in_fold == (r + 1) % N_FOLDS)
        tr_m = ~(is_elig & (in_fold == r)) & ~va_m
        enc = DenseEncoder(num, cat).fit(df[tr_m])
        src = make_views(df, num, cat, tr_m, enc)
        tgt_all = make_views(df, num, cat, te_m, enc)
        src_countries = sorted(set(src["country"]))
        rng = np.random.default_rng(SEED + r)
        print(f"\n[fold {r}] src {len(src['y']):,} | test {len(tgt_all['y']):,}",
              flush=True)

        # ---- SACR-I: prototypes from SOURCE data only ----------------------
        Zs_joint = np.hstack([np.nan_to_num(src["Zobs"]) * 0.6,
                              src["M"].astype(float) * 0.4])
        km = MiniBatchKMeans(N_PROTOTYPES, random_state=SEED, n_init=5,
                             batch_size=4096).fit(Zs_joint)
        # Each prototype's context is simply the rows nearest that prototype, with
        # the label mix left as it falls.  Taking the nearest n_pos positives and
        # nearest n_neg negatives separately -- as an earlier version did -- puts
        # the two classes at systematically different distances from the centroid
        # and manufactures an inverted distance/label association; it drove
        # macro-AUROC to 0.24, far below chance.
        proto_ctx = []
        for m_ in range(N_PROTOTYPES):
            cen = km.cluster_centers_[m_]
            d_ = np.linalg.norm(Zs_joint - cen[None, :], axis=1)
            order = np.argsort(d_)
            sel = order[: args.budget]
            ys = src["y"][sel]
            for cls in (0, 1):                      # a one-class context cannot be fitted
                if (ys == cls).sum() == 0:
                    extra = order[src["y"][order] == cls][:20]
                    if len(extra):
                        sel = np.concatenate([sel[: max(1, len(sel) - len(extra))],
                                              extra])
                        ys = src["y"][sel]
            proto_ctx.append(sel)

        Zt_joint = np.hstack([np.nan_to_num(tgt_all["Zobs"]) * 0.6,
                              tgt_all["M"].astype(float) * 0.4])
        assign = km.predict(Zt_joint)          # uses only each query's own row

        for mname in models:
            t0 = time.time()
            p_i = np.full(len(tgt_all["y"]), np.nan)
            for m_ in range(N_PROTOTYPES):
                q = np.where(assign == m_)[0]
                if not len(q):
                    continue
                idx = proto_ctx[m_]
                if len(np.unique(src["y"][idx])) < 2:
                    continue
                p_i[q] = predict(mname, src["Z"][idx], src["y"][idx],
                                 tgt_all["Z"][q], n_estimators=1)
            ok = ~np.isnan(p_i)
            pc = per_country(tgt_all["y"][ok], p_i[ok], tgt_all["country"][ok])
            rows.append({"fold": r, "model": mname, "variant": "SACR-I",
                         "n_prototypes": N_PROTOTYPES, "budget": args.budget,
                         "seconds": round(time.time() - t0, 1), **macro_country(pc)})
            print(f"  {mname} SACR-I  macro-AUROC {rows[-1]['macro_auroc']:.4f} "
                  f"({rows[-1]['seconds']:.0f}s)", flush=True)

            # ---- SACR-T and a random-global control, per target country -----
            for variant in ["SACR-T", "RandomGlobal"]:
                t0 = time.time()
                p_t = np.full(len(tgt_all["y"]), np.nan)
                for t in sorted(set(tgt_all["country"])):
                    tm = tgt_all["country"] == t
                    tgt = {"Zobs": tgt_all["Zobs"][tm], "M": tgt_all["M"][tm]}
                    rank = np.array([c for c in
                                     D.loc[t, src_countries].sort_values().index])
                    if variant == "SACR-T":
                        idx = ctx_sacr(src, args.budget, rng, tgt=tgt,
                                       country_rank=rank, R=SACR_TUNED["R"],
                                       lam=SACR_TUNED["lam"])
                    else:
                        idx = CONTEXT_METHODS["RandomGlobal"](src, args.budget, rng)
                    if len(np.unique(src["y"][idx])) < 2:
                        continue
                    p_t[tm] = predict(mname, src["Z"][idx], src["y"][idx],
                                      tgt_all["Z"][tm], n_estimators=1)
                ok = ~np.isnan(p_t)
                pc = per_country(tgt_all["y"][ok], p_t[ok], tgt_all["country"][ok])
                rows.append({"fold": r, "model": mname, "variant": variant,
                             "n_prototypes": np.nan, "budget": args.budget,
                             "seconds": round(time.time() - t0, 1), **macro_country(pc)})
                print(f"  {mname} {variant:12s} macro-AUROC "
                      f"{rows[-1]['macro_auroc']:.4f} ({rows[-1]['seconds']:.0f}s)",
                      flush=True)
            save_csv(pd.DataFrame(rows), RESULTS / f"{args.out}.csv")

    res = pd.DataFrame(rows)
    save_csv(res, RESULTS / f"{args.out}.csv")
    print("\n=== SACR VARIANTS ===")
    print(res.groupby(["model", "variant"])
          [["macro_auroc", "macro_auprc", "macro_brier", "macro_ece", "seconds"]]
          .mean().round(4).to_string())


if __name__ == "__main__":
    main()
