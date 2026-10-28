"""Region-held-out evaluation (plan section 5, 'region OOD').

Regions are derived from the data rather than an external table: each country is
placed at the median coordinate of its units and countries are clustered into
geographic macro-regions.  Holding out a whole region is a strictly harder
generalisation test than holding out a country, because no neighbouring country
of the target remains in training.
"""
from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from common import DOMAIN, META, PROC, RESULTS, SEED, TARGET, save_csv
from features import build_features
from modeling import all_metrics, get_set, macro_country, per_country
from runners import RUNNERS

warnings.filterwarnings("ignore")
N_REGIONS = 6
PRED = RESULTS / "preds_region"
PRED.mkdir(parents=True, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="LogisticRegression,LightGBM,CatBoost")
    ap.add_argument("--fset", default="X_core")
    ap.add_argument("--out", default="region_ood")
    args = ap.parse_args()
    models = args.models.split(",")

    df = build_features(pd.read_parquet(PROC / "census_primary.parquet"))
    y = df[TARGET].values.astype(int)
    cf = pd.read_csv(META / "country_folds.csv")
    num, cat = get_set(args.fset)
    country = df[DOMAIN].values
    eligible = set(cf.loc[cf.eligible_eval, DOMAIN])

    cen = (df.groupby(DOMAIN, observed=True)[["lat", "lon"]]
           .median().astype("float64").dropna())
    # cluster on the unit sphere so the antimeridian does not split a region
    rad = np.radians(cen.values)
    xyz = np.c_[np.cos(rad[:, 0]) * np.cos(rad[:, 1]),
                np.cos(rad[:, 0]) * np.sin(rad[:, 1]),
                np.sin(rad[:, 0])]
    km = KMeans(N_REGIONS, random_state=SEED, n_init=10).fit(xyz)
    reg = pd.DataFrame({DOMAIN: cen.index, "region": km.labels_})
    reg["eligible_eval"] = reg[DOMAIN].isin(eligible)
    reg = reg.merge(cen.reset_index(), on=DOMAIN)
    save_csv(reg, META / "country_regions.csv")
    print(reg[reg.eligible_eval].groupby("region")
          .agg(n_countries=(DOMAIN, "size"), lat=("lat", "mean"),
               lon=("lon", "mean")).round(1).to_string())

    region_of = dict(zip(reg[DOMAIN], reg["region"]))
    in_reg = np.array([region_of.get(c, -1) for c in country])
    is_elig = np.isin(country, list(eligible))

    rows = []
    for r in range(N_REGIONS):
        te_m = is_elig & (in_reg == r)
        if te_m.sum() < 2000 or len(set(country[te_m])) < 3:
            print(f"[region {r}] skipped (too small)")
            continue
        va_r = (r + 1) % N_REGIONS
        va_m = is_elig & (in_reg == va_r)
        if va_m.sum() < 1000:
            va_m = is_elig & (in_reg == (r + 2) % N_REGIONS)
        tr_m = ~te_m & ~va_m
        print(f"\n[region {r}] train {tr_m.sum():,} | val {va_m.sum():,} | "
              f"test {te_m.sum():,} ({len(set(country[te_m]))} countries)", flush=True)
        for mname in models:
            t0 = time.time()
            p = RUNNERS[mname](df[tr_m], df[va_m], df[te_m], y[tr_m], y[va_m], num, cat)
            pc = per_country(y[te_m], p, country[te_m])
            rows.append({"region": r, "model": mname, "feature_set": args.fset,
                         "n_test": int(te_m.sum()),
                         "n_countries": len(set(country[te_m])),
                         "seconds": round(time.time() - t0, 1),
                         **{f"pooled_{k}": v for k, v in
                            all_metrics(y[te_m], p).items()},
                         **macro_country(pc)})
            pd.DataFrame({DOMAIN: country[te_m], "y": y[te_m],
                          "p": p.astype("float32")}).to_parquet(
                PRED / f"region{r}__{mname}__{args.fset}.parquet", index=False)
            print(f"    {mname:20s} macro-AUROC {rows[-1]['macro_auroc']:.4f}",
                  flush=True)
            save_csv(pd.DataFrame(rows), RESULTS / f"{args.out}.csv")

    res = pd.DataFrame(rows)
    save_csv(res, RESULTS / f"{args.out}.csv")
    print("\n=== REGION-HELD-OUT ===")
    print(res.groupby("model")[["macro_auroc", "macro_auprc", "macro_brier",
                                "macro_ece", "worst_auroc"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
