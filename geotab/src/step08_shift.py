"""Phase F - country domain profiles, shift metrics and domain clustering.

Profiles use X_core / X_context features only and NEVER the label, so a profile
is computable for an unseen country from its unlabeled batch alone.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
from scipy.stats import wasserstein_distance
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA

from common import DOMAIN, META, PROC, RESULTS, SEED, TARGET, save_csv, save_json
from features import build_features
from modeling import get_set

warnings.filterwarnings("ignore")

QUANTS = [0.1, 0.25, 0.5, 0.75, 0.9]
WD_SAMPLE = 3000       # cap per-country vectors for the pairwise Wasserstein loop


def build_profiles(df, num, cat):
    """phi_c = (numeric quantile/moment summary, categorical frequencies, missingness)."""
    countries = sorted(df[DOMAIN].dropna().unique())
    num_prof, cat_prof, miss_prof, raw_num = {}, {}, {}, {}
    cat_levels = {c: list(df[c].astype("string").fillna("<MISSING>")
                          .value_counts().index[:30]) + ["<OTHER>"] for c in cat}
    for c in countries:
        sub = df[df[DOMAIN] == c]
        v = {}
        rn = {}
        for f in num:
            x = pd.to_numeric(sub[f], errors="coerce").astype(float).dropna().values
            if len(x) > WD_SAMPLE:
                x = np.random.default_rng(SEED).choice(x, WD_SAMPLE, replace=False)
            rn[f] = np.sort(x)
            if len(x) == 0:
                v.update({f"{f}_q{q}": np.nan for q in QUANTS})
                v[f"{f}_mean"] = np.nan
                v[f"{f}_std"] = np.nan
            else:
                for q in QUANTS:
                    v[f"{f}_q{q}"] = float(np.quantile(x, q))
                v[f"{f}_mean"] = float(x.mean())
                v[f"{f}_std"] = float(x.std())
        num_prof[c] = v
        raw_num[c] = rn
        cv = {}
        for f in cat:
            s = sub[f].astype("string").fillna("<MISSING>")
            s = s.where(s.isin(cat_levels[f]), "<OTHER>")
            fr = s.value_counts(normalize=True)
            for lv in cat_levels[f]:
                cv[f"{f}={lv}"] = float(fr.get(lv, 0.0))
        cat_prof[c] = cv
        miss_prof[c] = {f: float(sub[f].isna().mean()) for f in num + cat}
    return (countries, pd.DataFrame(num_prof).T, pd.DataFrame(cat_prof).T,
            pd.DataFrame(miss_prof).T, raw_num)


def js_divergence(p, q, eps=1e-12):
    p = np.asarray(p, float) + eps
    q = np.asarray(q, float) + eps
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    kl = lambda a, b: np.sum(a * np.log(a / b))
    return float(0.5 * kl(p, m) + 0.5 * kl(q, m))


def main():
    df = build_features(pd.read_parquet(PROC / "census_primary.parquet"))
    num, cat = get_set("X_context")          # richest profile; superset of X_core
    cf = pd.read_csv(META / "country_folds.csv")
    eligible = sorted(cf.loc[cf.eligible_eval, DOMAIN])
    df = df[df[DOMAIN].isin(cf[DOMAIN])]

    print(f"[1] profiles for {df[DOMAIN].nunique()} countries "
          f"({len(num)} numeric + {len(cat)} categorical)")
    countries, NP, CP, MP, raw = build_profiles(df, num, cat)

    cache = RESULTS / "country_distance_numeric_wasserstein.csv"
    if cache.exists():
        print("[2] reusing cached distance matrices")
        Dn = pd.read_csv(cache, index_col=0).reindex(index=countries,
                                                     columns=countries).values
        Dc = pd.read_csv(RESULTS / "country_distance_categorical_js.csv",
                         index_col=0).reindex(index=countries, columns=countries).values
        Dm = pd.read_csv(RESULTS / "country_distance_missingness_l1.csv",
                         index_col=0).reindex(index=countries, columns=countries).values
        n = len(countries)
        _skip = True
    else:
        _skip = False
    print("[2] pairwise distances (Wasserstein / Jensen-Shannon / missingness L1)")
    if _skip:
        pass
    else:
        n = len(countries)
        Dn = np.zeros((n, n)); Dc = np.zeros((n, n)); Dm = np.zeros((n, n))
        # normalise each numeric feature globally so Wasserstein terms are comparable
        scale = {}
        for f in num:
            x = pd.to_numeric(df[f], errors="coerce").astype(float).dropna().values
            s = np.subtract(*np.quantile(x, [0.75, 0.25])) if len(x) else 1.0
            scale[f] = s if s > 1e-9 else 1.0
        cat_cols = list(CP.columns)
        cat_groups = {}
        for f in cat:
            cat_groups[f] = [c for c in cat_cols if c.startswith(f + "=")]
        t0 = __import__("time").time()
        for i in range(n):
            if i % 25 == 0:
                print(f"    row {i}/{n}  ({__import__('time').time()-t0:.0f}s)", flush=True)
            for j in range(i + 1, n):
                a, b = countries[i], countries[j]
                wd = []
                for f in num:
                    xa, xb = raw[a][f], raw[b][f]
                    if len(xa) and len(xb):
                        wd.append(wasserstein_distance(xa, xb) / scale[f])
                Dn[i, j] = Dn[j, i] = float(np.mean(wd)) if wd else np.nan
                jsd = [js_divergence(CP.loc[a, cat_groups[f]].values,
                                     CP.loc[b, cat_groups[f]].values) for f in cat]
                Dc[i, j] = Dc[j, i] = float(np.mean(jsd))
                Dm[i, j] = Dm[j, i] = float(np.mean(np.abs(MP.loc[a].values - MP.loc[b].values)))

    for name, D in [("numeric_wasserstein", Dn), ("categorical_js", Dc),
                    ("missingness_l1", Dm)]:
        pd.DataFrame(D, index=countries, columns=countries).to_csv(
            RESULTS / f"country_distance_{name}.csv")
    print(f"    wrote 3 distance matrices ({n}x{n})")

    # combined distance; weights tuned later on validation folds (default equal)
    a_, b_, g_ = 1 / 3, 1 / 3, 1 / 3
    Dn_ = Dn / np.nanmax(Dn); Dc_ = Dc / np.nanmax(Dc); Dm_ = Dm / np.nanmax(Dm)
    D = a_ * Dn_ + b_ * Dc_ + g_ * Dm_
    pd.DataFrame(D, index=countries, columns=countries).to_csv(
        RESULTS / "country_distance_combined.csv")

    print("[3] domain clustering")
    Dsym = np.nan_to_num((D + D.T) / 2)
    np.fill_diagonal(Dsym, 0)
    prof = pd.concat([NP.fillna(NP.median()), CP, MP.add_prefix("miss_")], axis=1)
    prof = (prof - prof.mean()) / prof.std().replace(0, 1)
    prof = prof.fillna(0)
    pcs = PCA(n_components=2, random_state=SEED).fit_transform(prof.values)
    out = pd.DataFrame({DOMAIN: countries, "pc1": pcs[:, 0], "pc2": pcs[:, 1]})
    for k in (4, 6, 8):
        lab = AgglomerativeClustering(n_clusters=k, metric="precomputed",
                                      linkage="average").fit_predict(Dsym)
        out[f"cluster_k{k}"] = lab
    out["eligible_eval"] = out[DOMAIN].isin(eligible)
    save_csv(out, RESULTS / "country_clusters.csv")

    print("[4] shift severity of each eligible country vs its OOD training pool")
    idx = {c: i for i, c in enumerate(countries)}
    fold_of = dict(zip(cf[DOMAIN], cf["fold"]))
    N_FOLDS = int(cf["fold"].max()) + 1
    csize = df[DOMAIN].value_counts()
    cprev = df.groupby(DOMAIN, observed=True)[TARGET].mean()
    rows = []
    for c in eligible:
        r = fold_of[c]
        src = [s for s in countries
               if fold_of.get(s, -1) not in (r, (r + 1) % N_FOLDS) and s in idx]
        js = [idx[s] for s in src]
        i = idx[c]
        sizes = csize.reindex(src).fillna(0).values.astype(float)
        wts = sizes / sizes.sum()
        rows.append({
            DOMAIN: c, "fold": r,
            "d_numeric_min": float(np.nanmin(Dn_[i, js])),
            "d_numeric_wmean": float(np.nansum(Dn_[i, js] * wts)),
            "d_categorical_wmean": float(np.nansum(Dc_[i, js] * wts)),
            "d_missing_min": float(np.nanmin(Dm_[i, js])),
            "d_missing_wmean": float(np.nansum(Dm_[i, js] * wts)),
            "d_combined_min": float(np.nanmin(D[i, js])),
            "d_combined_wmean": float(np.nansum(D[i, js] * wts)),
            "n_rows": int(csize.get(c, 0)),
            "prevalence": float(cprev.get(c, np.nan)),
        })
    sev = pd.DataFrame(rows)
    sev = sev.merge(out[[DOMAIN, "cluster_k6", "pc1", "pc2"]], on=DOMAIN, how="left")
    save_csv(sev, RESULTS / "country_shift_severity.csv")
    print(sev.describe().loc[["mean", "min", "max"]].to_string())

    save_json({"weights": {"alpha_numeric": a_, "beta_categorical": b_,
                           "gamma_missing": g_},
               "n_countries": n, "n_eligible": len(eligible)},
              RESULTS / "shift_config.json")


if __name__ == "__main__":
    main()
