"""Shared data views for the TFM / retrieval experiments."""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import DOMAIN, META, PROC, SEED, TARGET
from features import build_features
from modeling import DenseEncoder, get_set

EVAL_CAP = 1200          # max test rows per country for the TFM track


def load_all(fset="X_core"):
    df = build_features(pd.read_parquet(PROC / "census_primary.parquet"))
    cf = pd.read_csv(META / "country_folds.csv")
    num, cat = get_set(fset)
    return df, cf, num, cat


def eval_subsample(df, cf, seed=SEED, cap=EVAL_CAP):
    """Fixed, seeded per-country evaluation subsample shared by every model."""
    path = META / f"eval_subsample_cap{cap}.npy"
    if path.exists():
        return np.load(path)
    rng = np.random.default_rng(seed)
    eligible = set(cf.loc[cf.eligible_eval, DOMAIN])
    keep = []
    for c, idx in df.groupby(DOMAIN, observed=True).indices.items():
        if c not in eligible:
            continue
        keep.append(idx if len(idx) <= cap else rng.choice(idx, cap, replace=False))
    out = np.sort(np.concatenate(keep))
    np.save(path, out)
    return out


def make_views(df, num, cat, mask, enc):
    """Dense standardised matrix, observed-value view, missingness mask and labels.

    `Z`     - what the model consumes (values + explicit missingness indicators).
    `Zobs`  - the *value* channel only, with the `__isna` indicator columns removed,
              so that the FeatureNN and MissingnessNN retrieval baselines stay
              genuinely distinct.
    `M`     - the raw per-column missingness mask.
    """
    d = df[mask]
    Z = enc.transform(d)
    keep = np.array([not c.endswith("__isna") for c in enc.cols_])
    M = d[num + cat].isna().values.astype(np.int8)
    return {"Z": Z, "Zobs": Z[:, keep], "M": M,
            "y": d[TARGET].values.astype(int),
            "country": d[DOMAIN].values,
            "index": np.where(mask)[0]}
