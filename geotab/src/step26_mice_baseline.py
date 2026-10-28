"""Does marginalising over missingness repair OOD calibration?

The generative-model proposal rests on one mechanism: a discriminative model
treats a missing cell as a *value*, and under missingness shift that value means
something different in the target country than in the source.  A generative model
would instead integrate over what the cell could have been.

Multiple imputation is the cheapest thing with the same property.  Four arms,
identical except for how missingness reaches the classifier:

  native     LightGBM sees NaN and may use missingness as a signal  (status quo)
  single     one deterministic imputation, then LightGBM            (imputation, no marginalisation)
  mice       M stochastic imputations -> M LightGBMs -> mean p      (marginalisation)
  mice+ind   as mice, plus explicit missingness indicators           (marginalisation, signal retained)

The imputer is fitted on source countries only and never sees the label.
"""
from __future__ import annotations

import argparse
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

from common import DOMAIN, META, PROC, RESULTS, SEED, TARGET, save_csv
from features import build_features
from modeling import all_metrics, get_set, macro_country, per_country

warnings.filterwarnings("ignore")
PRED = RESULTS / "preds_mice"
PRED.mkdir(parents=True, exist_ok=True)


def lgb_fit_predict(Xtr, ytr, Xva, yva, Xte, cat, seed):
    m = lgb.LGBMClassifier(n_estimators=1500, learning_rate=0.05, num_leaves=64,
                           min_child_samples=50, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, reg_lambda=1.0, verbose=-1,
                           n_jobs=8, random_state=seed)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="binary_logloss",
          categorical_feature=cat, callbacks=[lgb.early_stopping(60, verbose=False)])
    return m.predict_proba(Xte)[:, 1]


def frame(df, num, cat):
    """Numeric + ordinal smod_class for the imputer; name_script stays categorical."""
    X = pd.DataFrame(index=df.index)
    for c in num:
        X[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    # GHS-SMOD codes are an ordinal degree-of-urbanisation scale (11..30)
    X["smod_class"] = pd.to_numeric(df["smod_class"], errors="coerce").astype(float)
    X["name_script"] = df["name_script"].astype("string").fillna("<MISSING>").astype("category")
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=10)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--arms", default="native,single,mice,mice+ind")
    args = ap.parse_args()
    folds = [int(f) for f in args.folds.split(",")]
    arms = args.arms.split(",")

    df = build_features(pd.read_parquet(PROC / "census_primary.parquet"))
    y = df[TARGET].values.astype(int)
    cf = pd.read_csv(META / "country_folds.csv")
    num, cat = get_set("X_core")
    num = [c for c in num]                     # 12 numeric
    fold_of = dict(zip(cf[DOMAIN], cf["fold"]))
    N_FOLDS = int(cf["fold"].max()) + 1
    country = df[DOMAIN].values
    in_fold = np.array([fold_of.get(c, np.nan) for c in country], dtype=float)
    eligible = set(cf.loc[cf.eligible_eval, DOMAIN])
    is_elig = np.isin(country, list(eligible))

    X_all = frame(df, num, cat)
    imp_cols = num + ["smod_class"]            # columns the imputer touches
    cat_cols = ["name_script"]
    ind_cols = [f"{c}__isna" for c in imp_cols]

    rows = []
    for r in folds:
        te_m = is_elig & (in_fold == r)
        va_m = is_elig & (in_fold == (r + 1) % N_FOLDS)
        tr_m = ~te_m & ~va_m
        Xtr, Xva, Xte = X_all[tr_m], X_all[va_m], X_all[te_m]
        ytr, yva, yte = y[tr_m], y[va_m], y[te_m]
        levels = Xtr["name_script"].cat.categories.union(
            Xva["name_script"].cat.categories).union(Xte["name_script"].cat.categories)
        for X in (Xtr, Xva, Xte):
            X["name_script"] = X["name_script"].cat.set_categories(levels)
        M_tr, M_va, M_te = (X[imp_cols].isna().astype(float).values for X in (Xtr, Xva, Xte))
        print(f"\n[fold {r}] train {tr_m.sum():,} | val {va_m.sum():,} | test {te_m.sum():,} "
              f"| missing cells in test: {M_te.mean():.3f}", flush=True)

        def record(arm, p, seconds):
            pc = per_country(yte, p, country[te_m])
            rec = {"fold": r, "arm": arm, "M": (args.M if arm.startswith("mice") else 1),
                   "seconds": round(seconds, 1), **macro_country(pc),
                   **{f"pooled_{k}": v for k, v in all_metrics(yte, p).items()}}
            rows.append(rec)
            pd.DataFrame({DOMAIN: country[te_m], "y": yte, "p": p.astype("float32")}
                         ).to_parquet(PRED / f"ood_f{r}__{arm}.parquet", index=False)
            print(f"    {arm:9s} AUROC {rec['macro_auroc']:.4f}  Brier {rec['macro_brier']:.4f}  "
                  f"ECE {rec['macro_ece']:.4f}  worst {rec['worst_auroc']:.4f}  ({seconds:.0f}s)",
                  flush=True)
            save_csv(pd.DataFrame(rows), RESULTS / "mice_baseline.csv")

        # ---- native: NaN straight into LightGBM ------------------------------
        if "native" in arms:
            t0 = time.time()
            p = lgb_fit_predict(Xtr, ytr, Xva, yva, Xte, cat_cols, SEED)
            record("native", p, time.time() - t0)

        # ---- control: native NaN, but an M-model seed ensemble ---------------
        # mice+ind averages M classifiers.  If this arm matches it, the gain is
        # ensembling and the imputation contributes nothing.
        if "native-ens" in arms:
            t0 = time.time()
            P = [lgb_fit_predict(Xtr, ytr, Xva, yva, Xte, cat_cols, SEED + 100 * r + m_)
                 for m_ in range(args.M)]
            record("native-ens", np.mean(P, axis=0), time.time() - t0)

        # ---- single deterministic imputation ---------------------------------
        if "single" in arms:
            t0 = time.time()
            imp = IterativeImputer(max_iter=10, sample_posterior=False,
                                   initial_strategy="median", random_state=SEED)
            imp.fit(Xtr[imp_cols])
            def _s(X):
                Z = X.copy(); Z[imp_cols] = imp.transform(X[imp_cols]); return Z
            p = lgb_fit_predict(_s(Xtr), ytr, _s(Xva), yva, _s(Xte), cat_cols, SEED)
            record("single", p, time.time() - t0)

        # ---- MICE: M posterior draws, averaged --------------------------------
        if "mice" in arms or "mice+ind" in arms:
            t0 = time.time()
            imp = IterativeImputer(max_iter=10, sample_posterior=True,
                                   initial_strategy="median", random_state=SEED + r)
            imp.fit(Xtr[imp_cols])
            print(f"    imputer fitted ({time.time() - t0:.0f}s); drawing {args.M} imputations",
                  flush=True)
            P_plain, P_ind = [], []
            for m_ in range(args.M):
                Ztr, Zva, Zte = (X.copy() for X in (Xtr, Xva, Xte))
                # successive transform() calls draw fresh posterior samples
                Ztr[imp_cols] = imp.transform(Xtr[imp_cols])
                Zva[imp_cols] = imp.transform(Xva[imp_cols])
                Zte[imp_cols] = imp.transform(Xte[imp_cols])
                if "mice" in arms:
                    P_plain.append(lgb_fit_predict(Ztr, ytr, Zva, yva, Zte, cat_cols,
                                                   SEED + 100 * r + m_))
                if "mice+ind" in arms:
                    for Z, Mm in ((Ztr, M_tr), (Zva, M_va), (Zte, M_te)):
                        for j, c in enumerate(ind_cols):
                            Z[c] = Mm[:, j]
                    P_ind.append(lgb_fit_predict(Ztr, ytr, Zva, yva, Zte, cat_cols,
                                                 SEED + 100 * r + m_))
                print(f"      imputation {m_ + 1}/{args.M} done", flush=True)
            if P_plain:
                record("mice", np.mean(P_plain, axis=0), time.time() - t0)
            if P_ind:
                record("mice+ind", np.mean(P_ind, axis=0), time.time() - t0)

    res = pd.DataFrame(rows)
    prev = RESULTS / "mice_baseline.csv"
    if prev.exists() and args.arms != "native,single,mice,mice+ind":
        old = pd.read_csv(prev)
        old = old[~old["arm"].isin(res["arm"].unique())]
        res = pd.concat([old, res], ignore_index=True)
    save_csv(res, RESULTS / "mice_baseline.csv")

    # ------------------------------------------------------------ analysis --
    print("\n=== MACRO-COUNTRY, all folds ===")
    agg = res.groupby("arm")[["macro_auroc", "macro_auprc", "macro_brier", "macro_ece",
                              "worst_auroc", "p10_auroc"]].mean()
    order = [a for a in ["native", "native-ens", "single", "mice", "mice+ind"]
             if a in agg.index]
    print(agg.loc[order].round(4).to_string())

    sev = pd.read_csv(RESULTS / "country_shift_severity.csv")
    pcs = []
    for f in sorted(PRED.glob("ood_f*__*.parquet")):
        arm = f.stem.split("__")[1]
        d = pd.read_parquet(f)
        pc = per_country(d["y"].values, d["p"].values, d[DOMAIN].astype(str).values)
        pc["arm"] = arm
        pcs.append(pc)
    pcs = pd.concat(pcs, ignore_index=True).merge(sev, on=DOMAIN, how="left")
    save_csv(pcs, RESULTS / "mice_baseline_per_country.csv")

    print("\n=== does missingness distance still predict miscalibration? ===")
    print("  arm        rho(ECE, d_missing)      p      |  ECE in top-20% missingness-shift countries")
    hi = pcs["d_missing_wmean"] >= pcs["d_missing_wmean"].quantile(0.8)
    out = []
    for arm in order:
        g = pcs[pcs.arm == arm].dropna(subset=["ece", "d_missing_wmean"])
        rho, pv = spearmanr(g["d_missing_wmean"], g["ece"])
        ece_hi = pcs[(pcs.arm == arm) & hi]["ece"].mean()
        out.append({"arm": arm, "spearman_rho_ece_vs_dmissing": rho, "p": pv,
                    "ece_top20pct_missingness_shift": ece_hi})
        print(f"  {arm:9s}  {rho:+.3f}   {pv:.4f}   |  {ece_hi:.4f}")
    save_csv(pd.DataFrame(out), RESULTS / "mice_baseline_calibration_vs_shift.csv")

    print("\n=== paired country-level tests vs native (Wilcoxon) ===")
    piv = {k: pcs.pivot_table(index=DOMAIN, columns="arm", values=k)
           for k in ("auroc", "brier", "ece")}
    tests = []
    for arm in [a for a in order if a != "native"]:
        for k in ("auroc", "brier", "ece"):
            d_ = piv[k][[arm, "native"]].dropna()
            diff = d_[arm] - d_["native"]
            try:
                _, pv = wilcoxon(d_[arm], d_["native"])
            except ValueError:
                pv = np.nan
            tests.append({"arm": arm, "metric": k, "n_countries": len(d_),
                          "mean_diff_vs_native": float(diff.mean()),
                          "median_diff": float(diff.median()), "wilcoxon_p": pv})
            print(f"  {arm:9s} {k:6s}  mean diff {diff.mean():+.4f}   p={pv:.4f}   "
                  f"({'better' if (diff.mean() > 0) == (k == 'auroc') else 'worse'})")
    save_csv(pd.DataFrame(tests), RESULTS / "mice_baseline_tests.csv")


if __name__ == "__main__":
    main()
