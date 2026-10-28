"""Phase B - the leakage audit (Checks A-D + missingness leakage).

Writes: leakage_report.csv, single_feature_screen.csv, missingness_report.csv,
        feature_roles.csv, feature_redundancy.csv
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import DOMAIN, META, PROC, SEED, TARGET, save_csv
from feature_semantics import semantic_roles
from features import DERIVED, build_features, feature_sets

warnings.filterwarnings("ignore")

SCREEN_N = 200_000        # stratified subsample for the CV screens
N_FOLDS = 3
MIN_LEVEL_COUNT = 20      # rarer categories folded into an "other" bucket


# ------------------------------------------------------------------ utils ---
def cramers_v(x: pd.Series, y: pd.Series) -> float:
    ct = pd.crosstab(x.astype("string").fillna("<NA>"), y)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return np.nan
    chi2 = 0.0
    n = ct.values.sum()
    exp = np.outer(ct.sum(1), ct.sum(0)) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.nansum((ct.values - exp) ** 2 / exp)
    phi2 = chi2 / n
    r, k = ct.shape
    phi2c = max(0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rc = r - (r - 1) ** 2 / (n - 1)
    kc = k - (k - 1) ** 2 / (n - 1)
    denom = min(kc - 1, rc - 1)
    return float(np.sqrt(phi2c / denom)) if denom > 0 else np.nan


def mutual_info_cat(x: pd.Series, y: pd.Series) -> float:
    xs = x.astype("string").fillna("<NA>")
    ct = pd.crosstab(xs, y).values.astype(float)
    n = ct.sum()
    if n == 0:
        return np.nan
    pxy = ct / n
    px = pxy.sum(1, keepdims=True)
    py = pxy.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = pxy * np.log(pxy / (px * py))
    return float(np.nansum(t))


def cv_auc_numeric(v: np.ndarray, y: np.ndarray) -> tuple:
    """Single-feature LightGBM screen; NaN handled natively by the learner."""
    if np.all(np.isnan(v)) or len(np.unique(v[~np.isnan(v)])) < 2:
        return np.nan, np.nan
    X = v.reshape(-1, 1)
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    au, ap = [], []
    for tr, te in skf.split(X, y):
        m = lgb.LGBMClassifier(n_estimators=60, num_leaves=8, learning_rate=0.15,
                               min_child_samples=100, verbose=-1, n_jobs=4,
                               random_state=SEED)
        m.fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        au.append(roc_auc_score(y[te], p))
        ap.append(average_precision_score(y[te], p))
    return float(np.mean(au)), float(np.mean(ap))


def cv_auc_categorical(s: pd.Series, y: np.ndarray) -> tuple:
    """Out-of-fold target-mean encoding + shallow tree; leak-free within CV."""
    xs = s.astype("string").fillna("<MISSING>")
    vc = xs.value_counts()
    keep = set(vc[vc >= MIN_LEVEL_COUNT].index)
    xs = xs.where(xs.isin(keep), "<OTHER>")
    codes = pd.Categorical(xs).codes
    if len(np.unique(codes)) < 2:
        return np.nan, np.nan
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    au, ap = [], []
    prior = y.mean()
    for tr, te in skf.split(codes.reshape(-1, 1), y):
        dtr = pd.DataFrame({"c": codes[tr], "y": y[tr]})
        stats = dtr.groupby("c")["y"].agg(["mean", "size"])
        # 20-count smoothing towards the prior
        enc = (stats["mean"] * stats["size"] + prior * 20) / (stats["size"] + 20)
        p = pd.Series(codes[te]).map(enc).fillna(prior).values
        au.append(roc_auc_score(y[te], p))
        ap.append(average_precision_score(y[te], p))
    return float(np.mean(au)), float(np.mean(ap))


def main() -> None:
    print("[1] load + derive features")
    df = pd.read_parquet(PROC / "census_primary.parquet")
    df = build_features(df)
    y_full = df[TARGET].values.astype(int)

    roles = semantic_roles()
    derived_role = {n: ("USE_CORE" if s == "core" else "USE_CONTEXT") for n, k, s in DERIVED}
    derived_reason = {n: ("derived pre-outcome attribute of the unit" if s == "core"
                          else "derived knowledge-base-coverage / transductive country aggregate")
                      for n, k, s in DERIVED}

    all_cols = [c for c in df.columns if c != TARGET]

    print(f"[2] stratified screen subsample (n={SCREEN_N:,})")
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([
        rng.choice(np.where(y_full == k)[0],
                   size=min(int(SCREEN_N * (y_full == k).mean()), (y_full == k).sum()),
                   replace=False) for k in (0, 1)])
    rng.shuffle(idx)
    ds = df.iloc[idx]
    ys = y_full[idx]
    print(f"    screen n={len(ds):,}  prevalence={ys.mean():.4f}")

    print("[3] per-column screens (association, single-feature power, missingness)")
    rows = []
    for i, c in enumerate(all_cols, 1):
        s_full = df[c]
        s = ds[c]
        miss = s_full.isna()
        rec = {
            "column": c,
            "dtype": str(s_full.dtype),
            "missing_pct": float(miss.mean() * 100),
            "n_unique": int(s_full.nunique(dropna=True)),
        }
        is_num = pd.api.types.is_numeric_dtype(s_full) or pd.api.types.is_bool_dtype(s_full)

        # ---- Check B/C: association
        if is_num:
            v = pd.to_numeric(s, errors="coerce").astype(float).values
            ok = ~np.isnan(v)
            if ok.sum() > 100 and len(np.unique(v[ok])) > 1:
                rec["point_biserial_r"] = float(pointbiserialr(ys[ok], v[ok])[0])
                rec["spearman_r"] = float(spearmanr(ys[ok], v[ok])[0])
            rec["cramers_v"] = np.nan
            rec["mutual_information"] = np.nan
            rec["single_feature_auroc"], rec["single_feature_auprc"] = cv_auc_numeric(v, ys)
        else:
            rec["point_biserial_r"] = np.nan
            rec["spearman_r"] = np.nan
            rec["cramers_v"] = cramers_v(s, pd.Series(ys, index=s.index))
            rec["mutual_information"] = mutual_info_cat(s, pd.Series(ys, index=s.index))
            rec["single_feature_auroc"], rec["single_feature_auprc"] = cv_auc_categorical(s, ys)

        # ---- missingness leakage (computed on the FULL frame)
        m = miss.values.astype(int)
        rec["missing_rate_target_0"] = float(m[y_full == 0].mean())
        rec["missing_rate_target_1"] = float(m[y_full == 1].mean())
        rec["missingness_gap"] = abs(rec["missing_rate_target_1"] - rec["missing_rate_target_0"])
        rec["missingness_auroc"] = (float(roc_auc_score(y_full, -m))
                                    if 0 < m.mean() < 1 else np.nan)

        # ---- observed-only value signal (subpopulation where the column exists)
        if miss.mean() < 0.999 and (~miss).sum() > 2000:
            sub = ~ds[c].isna().values
            if sub.sum() > 1000 and len(np.unique(ys[sub])) == 2:
                if is_num:
                    a, _ = cv_auc_numeric(pd.to_numeric(ds[c][sub], errors="coerce")
                                          .astype(float).values, ys[sub])
                else:
                    a, _ = cv_auc_categorical(ds[c][sub], ys[sub])
                rec["observed_only_auroc"] = a
        rows.append(rec)
        if i % 20 == 0:
            print(f"    {i}/{len(all_cols)}")

    rep = pd.DataFrame(rows)

    print("[4] assign roles + flags")
    def role_of(c):
        if c in derived_role:
            return derived_role[c], derived_reason[c]
        return roles.get(c, ("UNKNOWN_REVIEW", "not classified by the semantic pass"))

    rep[["semantic_role", "semantic_reason"]] = pd.DataFrame(
        [role_of(c) for c in rep["column"]], index=rep.index)

    assoc = rep[["point_biserial_r", "spearman_r"]].abs().max(axis=1)
    mi_hi = rep["mutual_information"] > (rep["mutual_information"].median(skipna=True)
                                         + 5 * rep["mutual_information"].std(skipna=True))
    rep["flag_assoc"] = (assoc >= 0.80).fillna(False)
    rep["flag_cramers"] = (rep["cramers_v"] >= 0.80).fillna(False)
    rep["flag_mi_outlier"] = mi_hi.fillna(False)
    rep["flag_sf_auroc_090"] = (rep["single_feature_auroc"] >= 0.90).fillna(False)
    rep["flag_sf_auroc_097"] = (rep["single_feature_auroc"] >= 0.97).fillna(False)
    rep["flag_missingness"] = ((rep["missingness_gap"] >= 0.50) |
                               (rep["missingness_auroc"] >= 0.90)).fillna(False)
    flagcols = [c for c in rep.columns if c.startswith("flag_")]
    rep["n_flags"] = rep[flagcols].sum(axis=1)
    rep["statistically_suspicious"] = rep["n_flags"] > 0

    save_csv(rep.sort_values("single_feature_auroc", ascending=False),
             META / "leakage_report.csv")
    save_csv(rep[["column", "single_feature_auroc", "single_feature_auprc",
                  "point_biserial_r", "spearman_r", "cramers_v", "mutual_information",
                  "observed_only_auroc", "semantic_role"]]
             .sort_values("single_feature_auroc", ascending=False),
             META / "single_feature_screen.csv")
    save_csv(rep[["column", "missing_pct", "missing_rate_target_0", "missing_rate_target_1",
                  "missingness_gap", "missingness_auroc", "semantic_role", "flag_missingness"]]
             .sort_values("missingness_auroc", ascending=False),
             META / "missingness_report.csv")

    print("\n[5] audit reconciliation: semantics vs statistics")
    kept = rep["semantic_role"].isin(["USE_CORE", "USE_CONTEXT"])
    conflict = rep[kept & rep["statistically_suspicious"]]
    print(f"    kept-by-semantics but statistically flagged: {len(conflict)}")
    if len(conflict):
        print(conflict[["column", "semantic_role", "single_feature_auroc",
                        "missingness_auroc", "missingness_gap", "n_flags"]]
              .to_string(index=False))
    dropped_but_weak = rep[(rep["semantic_role"] == "LEAKAGE_DROP") &
                           (rep["single_feature_auroc"] < 0.55)]
    print(f"\n    dropped-by-semantics but weak signal: {len(dropped_but_weak)} "
          "(dropped anyway: provenance argument is primary)")

    print("\n[6] top-20 columns by single-feature AUROC")
    print(rep.nlargest(20, "single_feature_auroc")[
        ["column", "single_feature_auroc", "missingness_auroc", "semantic_role"]
    ].to_string(index=False))

    print("\n[7] feature-feature redundancy inside the candidate sets")
    fs = feature_sets()
    num = fs["context"]["num"]
    Xn = ds[num].apply(pd.to_numeric, errors="coerce").astype(float)
    corr = Xn.corr(method="spearman").abs()
    pairs = []
    for i in range(len(num)):
        for j in range(i + 1, len(num)):
            v = corr.iloc[i, j]
            if pd.notna(v) and v >= 0.95:
                pairs.append({"a": num[i], "b": num[j], "abs_spearman": float(v)})
    red = pd.DataFrame(pairs).sort_values("abs_spearman", ascending=False) \
        if pairs else pd.DataFrame(columns=["a", "b", "abs_spearman"])
    save_csv(red, META / "feature_redundancy.csv")
    print(f"    {len(red)} pairs with |rho| >= 0.95")
    if len(red):
        print(red.to_string(index=False))

    print("\n[8] feature_roles.csv")
    fr = rep[["column", "semantic_reason", "dtype", "missing_pct", "n_unique",
              "point_biserial_r", "spearman_r", "cramers_v", "mutual_information",
              "single_feature_auroc", "single_feature_auprc", "missingness_auroc",
              "missingness_gap", "semantic_role", "n_flags"]].copy()
    fr = fr.rename(columns={"semantic_role": "role", "semantic_reason": "reason"})
    core_set = set(fs["core"]["num"]) | set(fs["core"]["cat"])
    ctx_set = (set(fs["context"]["num"]) | set(fs["context"]["cat"])) - core_set
    fr["in_X_core"] = fr["column"].isin(core_set)
    fr["in_X_context"] = fr["column"].isin(core_set | ctx_set)
    save_csv(fr.sort_values(["role", "column"]), META / "feature_roles.csv")

    print("\n=== ROLE COUNTS ===")
    print(fr["role"].value_counts().to_string())
    print(f"\nX_core     : {len(core_set)} features")
    print(f"X_context  : {len(core_set | ctx_set)} features")


if __name__ == "__main__":
    main()
