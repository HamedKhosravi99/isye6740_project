"""Is the high IID AUROC of X_core leakage, or is the target nearly determined by
(country x admin tier)?  Decompose it.

  L1  (country x tier) target-rate lookup, encoded on train only
  L2  X_core with a *properly* randomised missingness blind
  L3  X_core without any geographic coordinate
  L4  X_core within a single country (no cross-country memorisation possible)
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from common import DOMAIN, PROC, RESULTS, SEED, TARGET, save_csv
from features import build_features
from modeling import all_metrics, get_set, tree_matrix

warnings.filterwarnings("ignore")
rng = np.random.default_rng(SEED)


def fit_lgb(Xtr, ytr, Xte, cat):
    m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=64,
                           min_child_samples=50, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, reg_lambda=1.0, verbose=-1,
                           n_jobs=10, random_state=SEED)
    m.fit(Xtr, ytr, categorical_feature=cat)
    return m, m.predict_proba(Xte)[:, 1]


def randomised_blind(X, num, cat, tr):
    """Destroy the missingness channel by drawing each NA from the *observed*
    training marginal, so an NA row becomes statistically indistinguishable."""
    Xb = X.copy()
    for c in num:
        obs = X.loc[tr, c].dropna().values
        na = Xb[c].isna().values
        if na.any() and len(obs):
            Xb.loc[na, c] = rng.choice(obs, size=int(na.sum()), replace=True)
    for c in cat:
        s = X[c].astype("string")
        na = np.asarray(s.eq("<MISSING>").fillna(False), dtype=bool)
        obs = s[tr & ~na].dropna()
        if na.any() and len(obs):
            s = s.copy()
            s[na] = rng.choice(np.asarray(obs, dtype=object), size=int(na.sum()),
                               replace=True)
        Xb[c] = s.astype("category")
    return Xb


def main():
    df = build_features(pd.read_parquet(PROC / "census_primary.parquet"))
    y = df[TARGET].values.astype(int)
    split = np.load(PROC / "iid_split.npy", allow_pickle=True)
    tr, te = split == "train", split == "test"
    num, cat = get_set("X_core")
    rows = []

    # ---- L1: (country x tier) lookup ---------------------------------------
    key = df[DOMAIN].astype("string") + "|" + df["admin_tier"].astype("string")
    prior = y[tr].mean()
    st = pd.DataFrame({"k": key[tr], "y": y[tr]}).groupby("k")["y"].agg(["mean", "size"])
    enc = (st["mean"] * st["size"] + prior * 20) / (st["size"] + 20)
    for name, k in [("country_x_tier_lookup", key),
                    ("country_lookup", df[DOMAIN].astype("string")),
                    ("tier_lookup", df["admin_tier"].astype("string"))]:
        s_ = pd.DataFrame({"k": k[tr], "y": y[tr]}).groupby("k")["y"].agg(["mean", "size"])
        e_ = (s_["mean"] * s_["size"] + prior * 20) / (s_["size"] + 20)
        p = k[te].map(e_).fillna(prior).values.astype(float)
        m = all_metrics(y[te], p); m["variant"] = name; m["n_features"] = 1
        rows.append(m)

    # ---- L2 / L3 / L4 -------------------------------------------------------
    X = tree_matrix(df, num, cat)
    _, p = fit_lgb(X[tr], y[tr], X[te], cat)
    m = all_metrics(y[te], p); m.update(variant="X_core", n_features=X.shape[1]); rows.append(m)

    Xb = randomised_blind(X, num, cat, tr)
    _, p = fit_lgb(Xb[tr], y[tr], Xb[te], cat)
    m = all_metrics(y[te], p); m.update(variant="X_core_randomised_missing_blind",
                                        n_features=X.shape[1]); rows.append(m)

    geo = ["lat", "lon", "abs_lat"]
    ng = [c for c in num if c not in geo]
    Xg = tree_matrix(df, ng, cat)
    _, p = fit_lgb(Xg[tr], y[tr], Xg[te], cat)
    m = all_metrics(y[te], p); m.update(variant="X_core_no_geo", n_features=Xg.shape[1])
    rows.append(m)

    Xt = tree_matrix(df, [c for c in num if c != "admin_tier_num"], cat)
    _, p = fit_lgb(Xt[tr], y[tr], Xt[te], cat)
    m = all_metrics(y[te], p); m.update(variant="X_core_no_tier", n_features=Xt.shape[1])
    rows.append(m)

    res = pd.DataFrame(rows)[["variant", "n_features", "auroc", "auprc", "brier", "ece"]]
    save_csv(res, RESULTS / "core_iid_decomposition.csv")
    print("=== IID decomposition of X_core performance ===")
    print(res.to_string(index=False))

    # ---- L5: within-country AUROC of X_core --------------------------------
    print("\n=== within-country IID AUROC (X_core), 15 largest eligible countries ===")
    _, p_full = fit_lgb(X[tr], y[tr], X[te], cat)
    dte = pd.DataFrame({"y": y[te], "p": p_full, "c": df.loc[te, DOMAIN].values})
    wc = []
    for c, sub in dte.groupby("c"):
        if len(sub) >= 500 and sub["y"].nunique() == 2:
            wc.append({DOMAIN: c, "n": len(sub), "prev": sub["y"].mean(),
                       "auroc": roc_auc_score(sub["y"], sub["p"]),
                       "auprc": average_precision_score(sub["y"], sub["p"])})
    wc = pd.DataFrame(wc).sort_values("n", ascending=False)
    save_csv(wc, RESULTS / "core_iid_within_country.csv")
    print(wc.head(15).to_string(index=False))
    print(f"\nmacro within-country AUROC: {wc.auroc.mean():.4f} "
          f"(vs pooled {res.loc[res.variant=='X_core','auroc'].iloc[0]:.4f})")

    # ---- feature importance -------------------------------------------------
    m_, _ = fit_lgb(X[tr], y[tr], X[te], cat)
    imp = pd.DataFrame({"feature": X.columns,
                        "gain": m_.booster_.feature_importance("gain")})
    imp["gain_pct"] = imp.gain / imp.gain.sum() * 100
    print("\n=== X_core feature importance (gain %) ===")
    print(imp.sort_values("gain", ascending=False).to_string(index=False))
    save_csv(imp.sort_values("gain", ascending=False), RESULTS / "core_importance.csv")


if __name__ == "__main__":
    main()
