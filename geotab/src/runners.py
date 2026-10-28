"""Model runners shared by the IID / OOD / few-shot / quality experiments."""
from __future__ import annotations

import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression

from common import SEED
from ft_transformer import CatCodec, FTTransformerClassifier
from modeling import DenseEncoder, tree_matrix

warnings.filterwarnings("ignore")


def _cat_str(X, cat):
    X = X.copy()
    for c in cat:
        X[c] = X[c].astype(str)
    return X


def run_logreg(dtr, dva, dte, ytr, yva, num, cat, **kw):
    enc = DenseEncoder(num, cat).fit(dtr)
    m = LogisticRegression(max_iter=3000, C=1.0, n_jobs=8, random_state=SEED)
    m.fit(enc.transform(dtr), ytr)
    return m.predict_proba(enc.transform(dte))[:, 1]


def run_lightgbm(dtr, dva, dte, ytr, yva, num, cat, **kw):
    Xtr, Xva, Xte = (tree_matrix(d, num, cat) for d in (dtr, dva, dte))
    # keep category dictionaries aligned across the three frames
    for c in cat:
        levels = Xtr[c].cat.categories.union(Xva[c].cat.categories).union(Xte[c].cat.categories)
        for X in (Xtr, Xva, Xte):
            X[c] = X[c].cat.set_categories(levels)
    m = lgb.LGBMClassifier(n_estimators=1500, learning_rate=0.05, num_leaves=64,
                           min_child_samples=50, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, reg_lambda=1.0, verbose=-1,
                           n_jobs=8, random_state=SEED)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="binary_logloss",
          categorical_feature=cat,
          callbacks=[lgb.early_stopping(60, verbose=False)])
    return m.predict_proba(Xte)[:, 1]


def run_catboost(dtr, dva, dte, ytr, yva, num, cat, **kw):
    Xtr, Xva, Xte = (_cat_str(tree_matrix(d, num, cat), cat) for d in (dtr, dva, dte))
    m = CatBoostClassifier(iterations=800, learning_rate=0.08, depth=6,
                           l2_leaf_reg=3.0, border_count=128, random_seed=SEED,
                           verbose=0, thread_count=8, early_stopping_rounds=50)
    m.fit(Xtr, ytr, cat_features=cat, eval_set=(Xva, yva))
    return m.predict_proba(Xte)[:, 1]


# FT-Transformer is trained on a stratified subsample: on this hardware a full
# 500k-row pass costs ~8 min/epoch on MPS, and 200k rows over 14-24 features is
# far past the point where the architecture is data-limited.  The subsample size
# is reported in the compute table.
FT_MAX_TRAIN = 200_000
FT_MAX_VAL = 40_000


def _subsample(d, y, n, seed=SEED):
    if len(d) <= n:
        return d, y
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    k_pos = max(1, int(round(n * len(pos) / len(y))))
    idx = np.concatenate([rng.choice(pos, min(k_pos, len(pos)), replace=False),
                          rng.choice(neg, min(n - k_pos, len(neg)), replace=False)])
    idx.sort()
    return d.iloc[idx], y[idx]


def run_ft(dtr, dva, dte, ytr, yva, num, cat, epochs=12, batch_size=4096, **kw):
    dtr, ytr = _subsample(dtr, ytr, FT_MAX_TRAIN)
    dva, yva = _subsample(dva, yva, FT_MAX_VAL, seed=SEED + 1)
    enc = DenseEncoder(num, [], add_missing_indicators=True).fit(dtr)
    cc = CatCodec(cat).fit(dtr)
    m = FTTransformerClassifier(n_cont=enc.transform(dtr[:1]).shape[1],
                                cat_cardinalities=cc.card_, epochs=epochs,
                                batch_size=batch_size, lr=3e-4, patience=3,
                                d_block=128, n_blocks=3, verbose=True)
    m.fit(enc.transform(dtr), cc.transform(dtr), ytr,
          enc.transform(dva), cc.transform(dva), yva)
    return m.predict_proba(enc.transform(dte), cc.transform(dte))


RUNNERS = {
    "LogisticRegression": run_logreg,
    "LightGBM": run_lightgbm,
    "CatBoost": run_catboost,
    "FT-Transformer": run_ft,
}
