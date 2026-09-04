"""Recompute the `SourceCalibratedOnK` few-shot regime with the corrected Platt fit.

The support sampling in step10 is a pure function of (fold, rep, K) through the
seed, and the source model is deterministic, so this reproduces exactly the same
support sets and query sets and only replaces the calibrated predictions.
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

from common import DOMAIN, RESULTS, SEED, save_csv
from modeling import DenseEncoder, all_metrics
from step10_fewshot import KS, N_REPEATS, lgb_fit, platt
from tfm_data import eval_subsample, load_all, make_views

warnings.filterwarnings("ignore")
REGIME = "SourceCalibratedOnK"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fset", default="X_core")
    ap.add_argument("--eval-cap", type=int, default=400)
    ap.add_argument("--file", default="fewshot")
    args = ap.parse_args()

    path = RESULTS / f"{args.file}.csv"
    old = pd.read_csv(path)
    target_rows = old[old.regime == REGIME]
    print(f"{len(target_rows)} {REGIME} rows to recompute "
          f"(of {len(old)} total)")

    df, cf, num, cat = load_all(args.fset)
    sub = eval_subsample(df, cf, cap=args.eval_cap)
    fold_of = dict(zip(cf[DOMAIN], cf["fold"]))
    N_FOLDS = int(cf["fold"].max()) + 1
    country = df[DOMAIN].values
    in_fold = np.array([fold_of.get(c, np.nan) for c in country], dtype=float)
    eligible = set(cf.loc[cf.eligible_eval, DOMAIN])
    is_elig = np.isin(country, list(eligible))

    wanted = set(map(tuple, target_rows[["fold", DOMAIN, "K", "rep"]].values))
    new_rows = []
    for r in sorted({int(f) for f, *_ in wanted}):
        te_m = np.zeros(len(df), bool); te_m[sub] = True
        te_m &= is_elig & (in_fold == r)
        va_m = is_elig & (in_fold == (r + 1) % N_FOLDS)
        tr_m = ~(is_elig & (in_fold == r)) & ~va_m
        enc = DenseEncoder(num, cat).fit(df[tr_m])
        src = make_views(df, num, cat, tr_m, enc)
        tgt_all = make_views(df, num, cat, te_m, enc)
        p_src_full = lgb_fit(src["Z"], src["y"], tgt_all["Z"])
        print(f"[fold {r}] source model refit ({tr_m.sum():,} rows)", flush=True)

        for t in sorted(set(tgt_all["country"])):
            tm = tgt_all["country"] == t
            yt = tgt_all["y"][tm]
            p_full = p_src_full[tm]
            n_t = len(yt)
            for K in KS:
                if K == 0 or K >= n_t - 50:
                    continue
                for rep in range(N_REPEATS[K]):
                    if (r, t, K, rep) not in wanted:
                        continue
                    rng = np.random.default_rng(SEED + 977 * r + 31 * rep + K)
                    pos, neg = np.where(yt == 1)[0], np.where(yt == 0)[0]
                    if len(pos) < 2 or len(neg) < 2:
                        continue
                    k_pos = max(1, min(len(pos) - 1, int(round(K * yt.mean()))))
                    k_neg = min(len(neg) - 1, K - k_pos)
                    if k_neg < 1:
                        continue
                    supp = np.concatenate([rng.choice(pos, k_pos, replace=False),
                                           rng.choice(neg, k_neg, replace=False)])
                    q = np.setdiff1d(np.arange(n_t), supp)
                    if len(np.unique(yt[q])) < 2:
                        continue
                    p = platt(p_full[supp], yt[supp], p_full[q])
                    m = all_metrics(yt[q], p)
                    m.update(fold=r, **{DOMAIN: t}, model="LightGBM",
                             regime=REGIME, K=K, rep=rep, n_support=len(supp))
                    new_rows.append(m)
    new = pd.DataFrame(new_rows)
    print(f"recomputed {len(new)} rows")

    keep = old[old.regime != REGIME]
    out = pd.concat([keep, new], ignore_index=True)
    save_csv(out, path)

    # sanity: recalibration must not change the ranking
    key = ["fold", DOMAIN, "K", "rep"]
    so = (out[(out.model == "LightGBM") & (out.regime == "SourceOnly")]
          .set_index(key)["auroc"])
    sc = new.set_index(key)["auroc"] if len(new) else pd.Series(dtype=float)
    j = pd.concat([so.rename("source_only"), sc.rename("calibrated")], axis=1).dropna()
    if len(j):
        d = (j.calibrated - j.source_only).abs()
        print(f"AUROC unchanged in {int((d < 1e-6).sum())} of {len(j)} pairs "
              f"(max |diff| {d.max():.2e})")
    agg = out.groupby(["model", "regime", "K"])[["auroc", "brier", "ece"]].mean()
    save_csv(agg.reset_index(), RESULTS / f"{args.file}_summary.csv")
    print("\n=== few-shot after correction ===")
    print(agg.round(4).to_string())


if __name__ == "__main__":
    main()
