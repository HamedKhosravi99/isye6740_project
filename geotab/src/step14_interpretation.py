"""Phase L - IID vs OOD feature importance, shortcut analysis and error analysis."""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import DOMAIN, META, PROC, RESULTS, SEED, TARGET, save_csv
from features import build_features
from modeling import all_metrics, get_set, per_country, tree_matrix

warnings.filterwarnings("ignore")
N_PERM_REPEAT = 3


def perm_importance(model, X, y, cat, base=None, rng=None):
    base = base if base is not None else roc_auc_score(y, model.predict_proba(X)[:, 1])
    out = {}
    for c in X.columns:
        drops = []
        for _ in range(N_PERM_REPEAT):
            Xp = X.copy()
            Xp[c] = Xp[c].sample(frac=1.0, random_state=rng.integers(1 << 30)).values
            drops.append(base - roc_auc_score(y, model.predict_proba(Xp)[:, 1]))
        out[c] = float(np.mean(drops))
    return out


def fit(X, y, cat):
    m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=64,
                           min_child_samples=50, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, verbose=-1, n_jobs=8,
                           random_state=SEED)
    m.fit(X, y, categorical_feature=cat)
    return m


def main():
    df = build_features(pd.read_parquet(PROC / "census_primary.parquet"))
    y = df[TARGET].values.astype(int)
    split = np.load(PROC / "iid_split.npy", allow_pickle=True)
    cf = pd.read_csv(META / "country_folds.csv")
    fold_of = dict(zip(cf[DOMAIN], cf["fold"]))
    N_FOLDS = int(cf["fold"].max()) + 1
    country = df[DOMAIN].values
    in_fold = np.array([fold_of.get(c, np.nan) for c in country], dtype=float)
    eligible = set(cf.loc[cf.eligible_eval, DOMAIN])
    is_elig = np.isin(country, list(eligible))
    rng = np.random.default_rng(SEED)

    rows = []
    for fset in ["X_core", "X_context"]:
        num, cat = get_set(fset)
        X = tree_matrix(df, num, cat)
        for c in cat:
            X[c] = X[c].cat.set_categories(X[c].cat.categories)

        # IID
        tr, te = split == "train", split == "test"
        m = fit(X[tr], y[tr], cat)
        sub = np.where(te)[0]
        sub = rng.choice(sub, min(60000, len(sub)), replace=False)
        gain = dict(zip(X.columns, m.booster_.feature_importance("gain")))
        perm = perm_importance(m, X.iloc[sub], y[sub], cat, rng=rng)
        for c in X.columns:
            rows.append({"feature_set": fset, "regime": "IID", "feature": c,
                         "gain": gain[c], "perm_auroc_drop": perm[c]})

        # country-OOD (fold 0 as the reference deployment split)
        te_m = is_elig & (in_fold == 0)
        va_m = is_elig & (in_fold == 1)
        tr_m = ~te_m & ~va_m
        m2 = fit(X[tr_m], y[tr_m], cat)
        sub2 = np.where(te_m)[0]
        sub2 = rng.choice(sub2, min(60000, len(sub2)), replace=False)
        gain2 = dict(zip(X.columns, m2.booster_.feature_importance("gain")))
        perm2 = perm_importance(m2, X.iloc[sub2], y[sub2], cat, rng=rng)
        for c in X.columns:
            rows.append({"feature_set": fset, "regime": "CountryOOD", "feature": c,
                         "gain": gain2[c], "perm_auroc_drop": perm2[c]})

    imp = pd.DataFrame(rows)
    imp["gain_pct"] = imp.groupby(["feature_set", "regime"])["gain"].transform(
        lambda s: s / s.sum() * 100)
    save_csv(imp, RESULTS / "feature_importance_iid_vs_ood.csv")

    print("=== IID vs OOD permutation importance (X_core) ===")
    piv = (imp[imp.feature_set == "X_core"]
           .pivot(index="feature", columns="regime", values="perm_auroc_drop"))
    piv["shortcut_delta"] = piv["IID"] - piv["CountryOOD"]
    print(piv.sort_values("shortcut_delta", ascending=False).round(4).to_string())
    save_csv(piv.reset_index(), RESULTS / "shortcut_analysis.csv")

    # -------------------------------------------------------- error analysis --
    print("\n=== error analysis on the hardest OOD countries ===")
    pc = pd.read_csv(RESULTS / "per_country_scores.csv")
    ood = pc[(pc.experiment == "CountryOOD") & (pc.feature_set == "X_core") &
             (pc.model == "LightGBM")].dropna(subset=["auroc"])
    sev = pd.read_csv(RESULTS / "country_shift_severity.csv")
    er = ood.merge(sev, on=DOMAIN, how="left").sort_values("auroc")
    save_csv(er, RESULTS / "error_analysis_countries.csv")
    print(er[[DOMAIN, "n", "prevalence_x", "auroc", "auprc", "ece",
              "d_combined_wmean", "d_missing_wmean", "cluster_k6"]]
          .head(12).round(4).to_string(index=False))
    print("\n--- easiest ---")
    print(er[[DOMAIN, "n", "prevalence_x", "auroc", "d_combined_wmean"]]
          .tail(6).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
