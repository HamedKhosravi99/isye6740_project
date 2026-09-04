"""Phase I - missingness robustness: natural, MCAR, and country-shaped masking."""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

from common import DOMAIN, META, RESULTS, SEED, TARGET, save_csv
from features import build_features
from modeling import all_metrics, get_set, macro_country, per_country
from runners import RUNNERS

warnings.filterwarnings("ignore")

MCAR_RATES = [0.0, 0.10, 0.30, 0.50]


def apply_mcar(d, cols, rate, rng):
    if rate <= 0:
        return d
    d = d.copy()
    for c in cols:
        m = rng.random(len(d)) < rate
        d.loc[d.index[m], c] = np.nan
    return d


def apply_country_shape(d, cols, profile, rng):
    """Impose a donor country's per-column missing rates on the evaluation set."""
    d = d.copy()
    for c in cols:
        target_rate = float(profile.get(c, 0.0))
        cur = d[c].isna().mean()
        extra = max(0.0, (target_rate - cur) / max(1e-9, 1 - cur))
        if extra > 0:
            obs = d.index[d[c].notna()]
            m = rng.random(len(obs)) < extra
            d.loc[obs[m], c] = np.nan
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="LightGBM,CatBoost")
    ap.add_argument("--fset", default="X_core")
    ap.add_argument("--folds", default="0,1,2")
    ap.add_argument("--out", default="missingness")
    args = ap.parse_args()
    models = args.models.split(",")
    folds = [int(f) for f in args.folds.split(",")]

    df = build_features(pd.read_parquet(RESULTS.parent / "data/processed/census_primary.parquet"))
    y = df[TARGET].values.astype(int)
    cf = pd.read_csv(META / "country_folds.csv")
    num, cat = get_set(args.fset)
    fold_of = dict(zip(cf[DOMAIN], cf["fold"]))
    N_FOLDS = int(cf["fold"].max()) + 1
    country = df[DOMAIN].values
    in_fold = np.array([fold_of.get(c, np.nan) for c in country], dtype=float)
    eligible = set(cf.loc[cf.eligible_eval, DOMAIN])
    is_elig = np.isin(country, list(eligible))

    # donor countries: the most and least complete eligible countries
    comp = (df[df[DOMAIN].isin(eligible)].groupby(DOMAIN, observed=True)[num + cat]
            .apply(lambda g: g.isna().mean().mean()))
    donor_hi = comp.idxmax()
    donor_lo = comp.idxmin()
    prof_hi = df[df[DOMAIN] == donor_hi][num + cat].isna().mean().to_dict()
    print(f"donor with heaviest missingness: {donor_hi} "
          f"(mean missing {comp.max():.3f}); most complete: {donor_lo} ({comp.min():.3f})")

    rows = []
    for r in folds:
        te_m = is_elig & (in_fold == r)
        va_m = is_elig & (in_fold == (r + 1) % N_FOLDS)
        tr_m = ~te_m & ~va_m
        rng = np.random.default_rng(SEED + r)
        for mname in models:
            for rate in MCAR_RATES:
                dte = apply_mcar(df[te_m], num + cat, rate, rng)
                p = RUNNERS[mname](df[tr_m], df[va_m], dte, y[tr_m], y[va_m], num, cat)
                pc = per_country(y[te_m], p, country[te_m])
                rows.append({"fold": r, "model": mname, "regime": "MCAR",
                             "rate": rate, **macro_country(pc)})
                print(f"  fold {r} {mname} MCAR {rate:.0%}: macro-AUROC "
                      f"{rows[-1]['macro_auroc']:.4f}", flush=True)
            dte = apply_country_shape(df[te_m], num + cat, prof_hi, rng)
            p = RUNNERS[mname](df[tr_m], df[va_m], dte, y[tr_m], y[va_m], num, cat)
            pc = per_country(y[te_m], p, country[te_m])
            rows.append({"fold": r, "model": mname, "regime": f"CountryShaped[{donor_hi}]",
                         "rate": np.nan, **macro_country(pc)})
            print(f"  fold {r} {mname} country-shaped: macro-AUROC "
                  f"{rows[-1]['macro_auroc']:.4f}", flush=True)
            save_csv(pd.DataFrame(rows), RESULTS / f"{args.out}.csv")

    res = pd.DataFrame(rows)
    save_csv(res, RESULTS / f"{args.out}.csv")
    shards = [f for f in sorted(RESULTS.glob("missingness*.csv"))
              if f.name != "missingness.csv"]
    if shards:
        allr = pd.concat([pd.read_csv(RESULTS / "missingness.csv")] if
                         (RESULTS / "missingness.csv").exists() else [], ignore_index=True)
        allr = pd.concat([allr] + [pd.read_csv(f) for f in shards], ignore_index=True)
        allr = allr.drop_duplicates(subset=["fold", "model", "regime", "rate"],
                                    keep="last")
        allr.to_csv(RESULTS / "missingness.csv", index=False)
        print(f"  merged {len(shards)} shard(s) -> missingness.csv ({len(allr)} rows)")
    print("\n=== MISSINGNESS ROBUSTNESS ===")
    print(res.groupby(["model", "regime", "rate"], dropna=False)["macro_auroc"]
          .mean().to_string())


if __name__ == "__main__":
    main()
