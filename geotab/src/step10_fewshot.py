"""Phase G - K-shot adaptation to a held-out country.

Classical adaptation regimes (plan 4.14): source-only, target-only-K,
source+K, source model recalibrated on K.
TFM regimes (plan 4.15): source context, source+K, target-only-K,
retrieved source + K (SACR).
"""
from __future__ import annotations

import argparse
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import DOMAIN, META, RESULTS, SEED, TARGET, save_csv
from modeling import DenseEncoder, all_metrics, get_set
from tfm import CONTEXT_METHODS, TFMS, ctx_sacr, predict
from tfm_data import eval_subsample, load_all, make_views

warnings.filterwarnings("ignore")

KS = [0, 8, 32, 128, 512]
N_REPEATS = {0: 1, 8: 5, 32: 5, 128: 3, 512: 3}
CTX_BUDGET = 2000


def lgb_fit(X, y, Xq, w=None):
    """Capacity is scaled to the sample size.

    With the default `min_child_samples=20` a K=8 target-only model cannot make a
    single split and returns the prior, which would report an adaptation failure
    that is an artefact of the hyperparameter rather than of the method.
    """
    n = len(y)
    m = lgb.LGBMClassifier(
        n_estimators=min(400, max(30, 8 * n)) if n < 2000 else 400,
        learning_rate=0.06 if n >= 2000 else 0.10,
        num_leaves=31 if n >= 2000 else int(np.clip(n // 4, 2, 31)),
        min_child_samples=20 if n >= 2000 else int(np.clip(n // 8, 1, 20)),
        min_child_weight=1e-3, min_split_gain=0.0,
        verbose=-1, n_jobs=6, random_state=SEED)
    m.fit(X, y, sample_weight=w)
    return m.predict_proba(Xq)[:, 1]


def platt(p_sup, y_sup, p_query):
    """Platt recalibration on the K labelled target rows, made safe for tiny K.

    Three departures from a plain two-parameter logistic fit, all needed because
    K can be 8:

    * **Smoothed targets.** Platt's own remedy for small-sample overfitting:
      fit against (N+ + 1)/(N+ + 2) and 1/(N- + 2) rather than hard 1/0 labels.
    * **Non-negative slope**, parameterised as exp(theta), so recalibration can
      never re-rank.  An unconstrained fit produced a negative slope in 18 of 169
      K-shot fits on this benchmark, exactly inverting the ranking (AUROC 0.729
      -> 0.271) and inflating the regime's mean AUROC by 0.026 on what is really
      a coin flip.
    * **A prior toward the identity map** (slope 1, intercept 0) with weight 1/K,
      so with few labels the fit stays near "leave the scores alone" instead of
      collapsing the slope to zero and turning every score into the same number.

    The regime therefore moves Brier and ECE while leaving AUROC essentially
    untouched, which is the question recalibration exists to answer.
    """
    from scipy.optimize import minimize

    eps = 1e-6
    ps = np.clip(np.asarray(p_sup, dtype=float), eps, 1 - eps)
    pq = np.clip(np.asarray(p_query, dtype=float), eps, 1 - eps)
    z = np.log(ps / (1 - ps))
    zq = np.log(pq / (1 - pq))
    y = np.asarray(y_sup, dtype=float)

    n_pos, n_neg = float(y.sum()), float((1 - y).sum())
    hi = (n_pos + 1.0) / (n_pos + 2.0)
    lo = 1.0 / (n_neg + 2.0)
    t = np.where(y > 0.5, hi, lo)
    lam = 1.0 / max(len(y), 1)

    def nll(theta):
        a = np.exp(theta[0])
        v = a * z + theta[1]
        ce = np.mean(np.logaddexp(0.0, v) - t * v)
        return float(ce + lam * (theta[0] ** 2 + theta[1] ** 2))

    best = minimize(nll, x0=np.zeros(2), method="Nelder-Mead",
                    options={"maxiter": 800, "xatol": 1e-5, "fatol": 1e-8})
    a, b = float(np.exp(best.x[0])), float(best.x[1])
    a = max(a, 1e-2)                      # keep the map strictly increasing
    return 1.0 / (1.0 + np.exp(-(a * zq + b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="LightGBM,TabPFN,TabICL")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--fset", default="X_core")
    ap.add_argument("--out", default="fewshot")
    ap.add_argument("--eval-cap", type=int, default=600)
    ap.add_argument("--n-countries", type=int, default=25)
    ap.add_argument("--ks", default="")
    ap.add_argument("--min-country-rows", type=int, default=0)
    args = ap.parse_args()
    models = args.models.split(",")
    folds = [int(f) for f in args.folds.split(",")]
    ks = [int(k) for k in args.ks.split(",")] if args.ks else KS

    df, cf, num, cat = load_all(args.fset)
    sub = eval_subsample(df, cf, cap=args.eval_cap)
    fold_of = dict(zip(cf[DOMAIN], cf["fold"]))
    N_FOLDS = int(cf["fold"].max()) + 1
    country = df[DOMAIN].values
    in_fold = np.array([fold_of.get(c, np.nan) for c in country], dtype=float)
    eligible = set(cf.loc[cf.eligible_eval, DOMAIN])
    is_elig = np.isin(country, list(eligible))
    D = pd.read_csv(RESULTS / "country_distance_combined.csv", index_col=0)

    # Few-shot with a foundation model is the most expensive experiment in the
    # suite, so it runs on a fixed subset of evaluation countries chosen to span
    # the shift-severity distribution evenly (same subset for every model).
    sev = pd.read_csv(RESULTS / "country_shift_severity.csv").sort_values("d_combined_wmean")
    if args.min_country_rows:
        sev = sev[sev["n_rows"] >= args.min_country_rows]
    if args.n_countries and args.n_countries < len(sev):
        take = np.linspace(0, len(sev) - 1, args.n_countries).round().astype(int)
        keep_countries = set(sev.iloc[take][DOMAIN])
    else:
        keep_countries = set(sev[DOMAIN])
    print(f"few-shot countries: {len(keep_countries)}")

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
        print(f"\n[fold {r}] src {len(src['y']):,} | test {len(tgt_all['y']):,}",
              flush=True)

        # one source-trained LightGBM per fold, reused across countries and K
        src_pred_cache = lgb_fit(src["Z"], src["y"], tgt_all["Z"])

        for t in sorted(set(tgt_all["country"]) & keep_countries):
            tm = tgt_all["country"] == t
            Zt, yt = tgt_all["Z"][tm], tgt_all["y"][tm]
            # SACR-T estimates the target profile from the *unlabeled* target batch
            tgt_profile = {"Zobs": tgt_all["Zobs"][tm], "M": tgt_all["M"][tm]}
            p_src_full = src_pred_cache[tm]
            rank = np.array([c for c in D.loc[t, src_countries].sort_values().index])
            n_t = len(yt)
            for K in ks:
                reps = N_REPEATS[K]
                if K > 0 and K >= n_t - 50:
                    continue
                for rep in range(reps):
                    rng = np.random.default_rng(SEED + 977 * r + 31 * rep + K)
                    if K == 0:
                        sup = np.array([], dtype=int)
                        q = np.arange(n_t)
                    else:
                        # support must contain both classes to be usable
                        pos, neg = np.where(yt == 1)[0], np.where(yt == 0)[0]
                        if len(pos) < 2 or len(neg) < 2:
                            continue
                        k_pos = max(1, min(len(pos) - 1, int(round(K * yt.mean()))))
                        k_neg = min(len(neg) - 1, K - k_pos)
                        if k_neg < 1:
                            continue
                        sup = np.concatenate([rng.choice(pos, k_pos, replace=False),
                                              rng.choice(neg, k_neg, replace=False)])
                        q = np.setdiff1d(np.arange(n_t), sup)
                    Zq, yq = Zt[q], yt[q]
                    if len(np.unique(yq)) < 2:
                        continue

                    def rec(model, regime, p):
                        m = all_metrics(yq, p)
                        m.update(fold=r, **{DOMAIN: t}, model=model, regime=regime,
                                 K=K, rep=rep, n_support=len(sup))
                        rows.append(m)

                    # ---------------- classical -------------------------------
                    if "LightGBM" in models:
                        rec("LightGBM", "SourceOnly", p_src_full[q])
                        if K > 0:
                            Zs, ys = Zt[sup], yt[sup]
                            if len(np.unique(ys)) == 2:
                                try:
                                    rec("LightGBM", "TargetOnlyK",
                                        lgb_fit(Zs, ys, Zq))
                                except Exception:
                                    pass
                                # source + K target, target upweighted
                                Xc = np.vstack([src["Z"], Zs])
                                yc = np.concatenate([src["y"], ys])
                                w = np.concatenate([np.ones(len(src["y"])),
                                                    np.full(len(ys),
                                                            max(1.0, len(src["y"]) / (10 * len(ys))))])
                                rec("LightGBM", "Source+K", lgb_fit(Xc, yc, Zq, w))
                                # recalibrate the source model on the K labels
                                try:
                                    rec("LightGBM", "SourceCalibratedOnK",
                                        platt(p_src_full[sup], ys, p_src_full[q]))
                                except Exception:
                                    pass

                    # ---------------- foundation models -----------------------
                    for mname in [m for m in models if m in TFMS]:
                        rngc = np.random.default_rng(SEED + r)
                        base = CONTEXT_METHODS["RandomGlobal"](src, CTX_BUDGET, rngc)
                        Xc, yc = src["Z"][base], src["y"][base]
                        try:
                            if K == 0:
                                rec(mname, "SourceContext",
                                    predict(mname, Xc, yc, Zq, n_estimators=1))
                            else:
                                Zs, ys = Zt[sup], yt[sup]
                                rec(mname, "Source+K",
                                    predict(mname, np.vstack([Xc, Zs]),
                                                np.concatenate([yc, ys]), Zq,
                                                n_estimators=1))
                                if len(np.unique(ys)) == 2 and len(ys) >= 8:
                                    rec(mname, "TargetOnlyK",
                                        predict(mname, Zs, ys, Zq, n_estimators=1))
                                sac = ctx_sacr(src, CTX_BUDGET, rngc,
                                               tgt=tgt_profile,
                                               country_rank=rank, R=5)
                                rec(mname, "SACR+K",
                                    predict(mname, np.vstack([src["Z"][sac], Zs]),
                                                np.concatenate([src["y"][sac], ys]),
                                                Zq, n_estimators=1))
                        except Exception as e:
                            print(f"      {mname} K={K} failed: {type(e).__name__}",
                                  flush=True)
            save_csv(pd.DataFrame(rows), RESULTS / f"{args.out}.csv")
            d_ = pd.DataFrame(rows)
            d_ = d_[(d_[DOMAIN] == t)]
            piv = d_.groupby(["model", "regime", "K"])["auroc"].mean()
            print(f"  {t} (n={n_t}) done: {len(d_)} records", flush=True)

    res = pd.DataFrame(rows)
    save_csv(res, RESULTS / f"{args.out}.csv")
    print("\n=== FEW-SHOT SUMMARY (macro over countries) ===")
    agg = (res.groupby(["model", "regime", "K"])["auroc"].mean().unstack("K"))
    print(agg.to_string())
    save_csv(agg.reset_index(), RESULTS / f"{args.out}_summary.csv")


if __name__ == "__main__":
    main()
