"""Phase C - quick conventional-classifier screen (the LazyPredict role).

Purpose is baseline selection only, not a headline result.
"""
from __future__ import annotations

import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

from common import DOMAIN, PROC, RESULTS, SEED, TARGET, save_csv
from features import build_features
from modeling import DenseEncoder, all_metrics, get_set, tree_matrix

warnings.filterwarnings("ignore")
N_SCREEN = 120_000


def main():
    df = build_features(pd.read_parquet(PROC / "census_primary.parquet"))
    y = df[TARGET].values.astype(int)
    split = np.load(PROC / "iid_split.npy", allow_pickle=True)
    num, cat = get_set("X_core")

    rng = np.random.default_rng(SEED)
    tr_idx = np.where(split == "train")[0]
    te_idx = np.where(split == "test")[0]
    tr_idx = rng.choice(tr_idx, size=min(N_SCREEN, len(tr_idx)), replace=False)
    te_idx = rng.choice(te_idx, size=min(40_000, len(te_idx)), replace=False)
    print(f"screen: train {len(tr_idx):,}  test {len(te_idx):,}")

    Xtree = tree_matrix(df, num, cat)
    enc = DenseEncoder(num, cat).fit(df.iloc[tr_idx])
    Xd_tr, Xd_te = enc.transform(df.iloc[tr_idx]), enc.transform(df.iloc[te_idx])
    ytr, yte = y[tr_idx], y[te_idx]
    print(f"dense encoding: {Xd_tr.shape[1]} columns")

    rows = []

    def run(name, fn):
        t0 = time.time()
        p = fn()
        m = all_metrics(yte, p)
        m.update(model=name, fit_seconds=round(time.time() - t0, 1))
        rows.append(m)
        print(f"  {name:26s} AUROC {m['auroc']:.4f}  AUPRC {m['auprc']:.4f}  "
              f"({m['fit_seconds']}s)")

    def sk(model, dense=True):
        def _():
            model.fit(Xd_tr, ytr)
            if hasattr(model, "predict_proba"):
                return model.predict_proba(Xd_te)[:, 1]
            d = model.decision_function(Xd_te)
            return 1 / (1 + np.exp(-d))
        return _

    run("LogisticRegression", sk(LogisticRegression(max_iter=2000, C=1.0, n_jobs=10)))
    run("RidgeClassifier", sk(RidgeClassifier(alpha=1.0)))
    run("LinearSVM", sk(LinearSVC(C=0.1, max_iter=3000)))
    run("kNN(k=25)", sk(KNeighborsClassifier(n_neighbors=25, n_jobs=10)))
    run("RandomForest", sk(RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                  n_jobs=10, random_state=SEED)))
    run("ExtraTrees", sk(ExtraTreesClassifier(n_estimators=300, min_samples_leaf=5,
                                              n_jobs=10, random_state=SEED)))
    run("HistGradientBoosting", sk(HistGradientBoostingClassifier(max_iter=300,
                                                                  random_state=SEED)))
    run("XGBoost", sk(xgb.XGBClassifier(n_estimators=400, max_depth=7, learning_rate=0.08,
                                        subsample=0.8, colsample_bytree=0.8,
                                        n_jobs=10, random_state=SEED,
                                        eval_metric="logloss")))

    def _lgb():
        m = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.06, num_leaves=64,
                               min_child_samples=50, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, verbose=-1, n_jobs=10,
                               random_state=SEED)
        m.fit(Xtree.iloc[tr_idx], ytr, categorical_feature=cat)
        return m.predict_proba(Xtree.iloc[te_idx])[:, 1]
    run("LightGBM", _lgb)

    def _cat():
        m = CatBoostClassifier(iterations=600, learning_rate=0.06, depth=8,
                               verbose=0, random_seed=SEED, thread_count=10)
        Xc = Xtree.copy()
        for c in cat:
            Xc[c] = Xc[c].astype(str)
        m.fit(Xc.iloc[tr_idx], ytr, cat_features=cat)
        return m.predict_proba(Xc.iloc[te_idx])[:, 1]
    run("CatBoost", _cat)

    res = pd.DataFrame(rows)[["model", "auroc", "auprc", "brier", "logloss", "ece",
                              "balanced_accuracy", "macro_f1", "fit_seconds"]]
    res = res.sort_values("auroc", ascending=False)
    save_csv(res, RESULTS / "baseline_screen.csv")
    print("\n=== BASELINE SCREEN (IID subsample, X_core) ===")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
