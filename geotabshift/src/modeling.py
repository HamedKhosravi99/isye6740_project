"""Shared modelling utilities: matrix construction, metrics, macro-country aggregation."""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, f1_score, log_loss, roc_auc_score)

from common import DOMAIN, ROOT, TARGET

warnings.filterwarnings("ignore")

with open(ROOT / "configs" / "features.json") as fh:
    FEATURES = json.load(fh)

MAX_ONEHOT_LEVELS = 40


def get_set(name: str):
    fs = FEATURES[name]
    return list(fs["numeric"]), list(fs["categorical"])


# ------------------------------------------------------------ matrices ------
def tree_matrix(df: pd.DataFrame, num, cat, blind_missing=False,
                fill: dict | None = None):
    """Frame for LightGBM/CatBoost/XGBoost: numeric floats + pandas categoricals."""
    X = pd.DataFrame(index=df.index)
    for c in num:
        X[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in cat:
        s = df[c].astype("string").fillna("<MISSING>")
        X[c] = s.astype("category")
    if blind_missing:
        # replace NA by the training median / a fixed level so missingness is unreadable
        for c in num:
            X[c] = X[c].fillna(fill["num"][c] if fill else X[c].median())
        for c in cat:
            X[c] = X[c].cat.add_categories(["<IMP>"]) if "<IMP>" not in X[c].cat.categories else X[c]
            X[c] = X[c].replace("<MISSING>", fill["cat"][c] if fill else "<IMP>")
    return X


class DenseEncoder:
    """One-hot (level-capped) + median-impute + standardise, for linear/neural/TFM models.

    `add_missing_indicators=False` gives the missingness-blinded ablation.
    """

    def __init__(self, num, cat, add_missing_indicators=True,
                 max_levels=MAX_ONEHOT_LEVELS, standardise=True):
        self.num, self.cat = list(num), list(cat)
        self.add_mi = add_missing_indicators
        self.max_levels = max_levels
        self.standardise = standardise

    def fit(self, df: pd.DataFrame):
        self.levels_ = {}
        for c in self.cat:
            vc = df[c].astype("string").fillna("<MISSING>").value_counts()
            self.levels_[c] = list(vc.index[: self.max_levels])
        self.med_ = {c: float(pd.to_numeric(df[c], errors="coerce").median())
                     if pd.to_numeric(df[c], errors="coerce").notna().any() else 0.0
                     for c in self.num}
        Z = self._raw(df)
        self.cols_ = list(Z.columns)
        self.mu_ = Z.mean(0).values if self.standardise else np.zeros(Z.shape[1])
        sd = Z.std(0).values if self.standardise else np.ones(Z.shape[1])
        self.sd_ = np.where(sd < 1e-9, 1.0, sd)
        return self

    def _raw(self, df):
        parts = {}
        for c in self.num:
            v = pd.to_numeric(df[c], errors="coerce").astype(float)
            if self.add_mi and df[c].isna().any() or self.add_mi:
                parts[f"{c}__isna"] = v.isna().astype(float).values
            parts[c] = v.fillna(self.med_[c]).values
        for c in self.cat:
            s = df[c].astype("string").fillna("<MISSING>")
            s = s.where(s.isin(self.levels_[c]), "<OTHER>")
            for lv in self.levels_[c] + ["<OTHER>"]:
                parts[f"{c}={lv}"] = (s == lv).astype(float).values
        Z = pd.DataFrame(parts, index=df.index)
        return Z

    def transform(self, df):
        Z = self._raw(df)
        Z = Z.reindex(columns=self.cols_, fill_value=0.0)
        A = (Z.values - self.mu_) / self.sd_
        return np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# -------------------------------------------------------------- metrics -----
def expected_calibration_error(y, p, n_bins=15):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def all_metrics(y, p, thr=0.5) -> dict:
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    out = {"n": int(len(y)), "prevalence": float(y.mean())}
    if len(np.unique(y)) < 2:
        return {**out, "auroc": np.nan, "auprc": np.nan, "brier": float(np.mean((p - y) ** 2)),
                "logloss": np.nan, "ece": expected_calibration_error(y, p),
                "balanced_accuracy": np.nan, "macro_f1": np.nan}
    yh = (p >= thr).astype(int)
    return {**out,
            "auroc": float(roc_auc_score(y, p)),
            "auprc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)),
            "logloss": float(log_loss(y, p)),
            "ece": expected_calibration_error(y, p),
            "balanced_accuracy": float(balanced_accuracy_score(y, yh)),
            "macro_f1": float(f1_score(y, yh, average="macro"))}


def per_country(y, p, countries) -> pd.DataFrame:
    d = pd.DataFrame({"y": np.asarray(y).astype(int), "p": np.asarray(p, dtype=float),
                      "c": np.asarray(countries)})
    rows = []
    for c, sub in d.groupby("c"):
        m = all_metrics(sub["y"].values, sub["p"].values)
        m[DOMAIN] = c
        rows.append(m)
    return pd.DataFrame(rows)


def macro_country(pc: pd.DataFrame) -> dict:
    ok = pc.dropna(subset=["auroc"])
    if not len(ok):
        return {}
    return {
        "macro_auroc": float(ok["auroc"].mean()),
        "median_auroc": float(ok["auroc"].median()),
        "p10_auroc": float(ok["auroc"].quantile(0.10)),
        "worst_auroc": float(ok["auroc"].min()),
        "macro_auprc": float(ok["auprc"].mean()),
        "macro_brier": float(pc["brier"].mean()),
        "macro_logloss": float(ok["logloss"].mean()),
        "macro_ece": float(pc["ece"].mean()),
        "macro_balanced_accuracy": float(ok["balanced_accuracy"].mean()),
        "macro_f1": float(ok["macro_f1"].mean()),
        "n_countries": int(len(ok)),
    }
