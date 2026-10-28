"""Phase B gate - the leakage sanity experiment (plan 3.12).

Model A: everything a naive modeller would keep after dropping the literal URL.
Model B: the frozen leakage-controlled X_core.
Model C: X_context.
Model D: X_core with missingness blinded (imputed), to show no residual
         missingness channel is doing the work.
"""
from __future__ import annotations

import json
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import DOMAIN, META, PROC, RESULTS, ROOT, SEED, TARGET, save_csv, save_json
from features import build_features
from modeling import all_metrics, get_set, tree_matrix

warnings.filterwarnings("ignore")

MAX_CAT_LEVELS = 200


def fit_lgb(Xtr, ytr, Xte, cat_cols):
    m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=64,
                           min_child_samples=50, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, reg_lambda=1.0, verbose=-1,
                           n_jobs=10, random_state=SEED)
    m.fit(Xtr, ytr, categorical_feature=cat_cols)
    return m, m.predict_proba(Xte)[:, 1]


def main():
    df = build_features(pd.read_parquet(PROC / "census_primary.parquet"))
    y = df[TARGET].values.astype(int)
    split = np.load(PROC / "iid_split.npy", allow_pickle=True)
    tr, te = split == "train", split == "test"
    roles = pd.read_csv(META / "feature_roles.csv")

    print(f"train {tr.sum():,}  test {te.sum():,}")
    out = []

    # ---------------- Model A: naive "keep everything" ----------------------
    drop_roles = {"TARGET", "IDENTIFIER_DROP", "FILTER", "DOMAIN"}
    a_cols = [c for c in roles.loc[~roles["role"].isin(drop_roles), "column"]
              if c in df.columns and c != TARGET]
    a_num, a_cat = [], []
    for c in a_cols:
        if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            a_num.append(c)
        elif df[c].nunique(dropna=True) <= MAX_CAT_LEVELS:
            a_cat.append(c)
    print(f"\n[A] naive leaky model: {len(a_num)} numeric + {len(a_cat)} categorical")
    XA = tree_matrix(df, a_num, a_cat)
    t0 = time.time()
    mA, pA = fit_lgb(XA[tr], y[tr], XA[te], a_cat)
    mA_metrics = all_metrics(y[te], pA)
    mA_metrics.update(model="LightGBM", feature_set="ALL_minus_literal_target",
                      n_features=XA.shape[1], fit_seconds=round(time.time() - t0, 1))
    out.append(mA_metrics)
    print(f"    AUROC {mA_metrics['auroc']:.4f}  AUPRC {mA_metrics['auprc']:.4f}")
    imp = pd.DataFrame({"feature": XA.columns, "gain": mA.booster_.feature_importance("gain")})
    imp = imp.sort_values("gain", ascending=False)
    print("    top leaky drivers:", ", ".join(imp.head(8)["feature"]))
    save_csv(imp, RESULTS / "leaky_model_importance.csv")

    # ---------------- Models B / C / D --------------------------------------
    for tag, setname, blind in [("B", "X_core", False), ("C", "X_context", False),
                                ("D", "X_core", True)]:
        num, cat = get_set(setname)
        fill = None
        if blind:
            Xtmp = tree_matrix(df[tr], num, cat)
            fill = {"num": {c: float(Xtmp[c].median()) for c in num},
                    "cat": {c: "<IMP>" for c in cat}}
        X = tree_matrix(df, num, cat, blind_missing=blind, fill=fill)
        t0 = time.time()
        _, p = fit_lgb(X[tr], y[tr], X[te], cat)
        m = all_metrics(y[te], p)
        label = setname + ("_missingness_blinded" if blind else "")
        m.update(model="LightGBM", feature_set=label, n_features=X.shape[1],
                 fit_seconds=round(time.time() - t0, 1))
        out.append(m)
        print(f"\n[{tag}] {label}: {X.shape[1]} features")
        print(f"    AUROC {m['auroc']:.4f}  AUPRC {m['auprc']:.4f}  Brier {m['brier']:.4f}")

    res = pd.DataFrame(out)[["model", "feature_set", "n_features", "n", "prevalence",
                             "auroc", "auprc", "brier", "logloss", "ece",
                             "balanced_accuracy", "macro_f1", "fit_seconds"]]
    save_csv(res, RESULTS / "leakage_sanity.csv")
    print("\n=== LEAKAGE SANITY (IID test) ===")
    print(res.to_string(index=False))
    gap = res.iloc[0]["auroc"] - res.iloc[1]["auroc"]
    print(f"\nleaky - leakage-safe AUROC gap: {gap:.4f}")
    blind_gap = res.iloc[1]["auroc"] - res.iloc[3]["auroc"]
    print(f"X_core - missingness-blinded X_core gap: {blind_gap:.4f} "
          "(small => no residual missingness channel)")


if __name__ == "__main__":
    main()
