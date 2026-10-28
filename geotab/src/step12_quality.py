"""Phase J - label-quality robustness: does the model ranking survive restricting
the benchmark to countries with better audited label precision?"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from common import DOMAIN, META, RESULTS, save_csv

warnings.filterwarnings("ignore")
PRED = RESULTS / "preds"


def main():
    cf = pd.read_csv(META / "country_folds.csv")
    subsets = {
        "Full": set(cf.loc[cf.eligible_eval, DOMAIN]),
        "Quality80": set(cf.loc[cf.Quality80.fillna(False), DOMAIN]),
        "Quality90": set(cf.loc[cf.Quality90.fillna(False), DOMAIN]),
        "HighConfidenceProvenance":
            set(cf.loc[cf.HighConfidenceProvenance.fillna(False), DOMAIN]),
    }
    for k, v in subsets.items():
        print(f"  {k:26s} {len(v)} countries")

    files = sorted(PRED.glob("ood_f*__*.parquet"))
    print(f"\nreading {len(files)} OOD prediction files")
    from modeling import per_country
    rows = []
    for f in files:
        _, model, fset = f.stem.split("__")
        fold = int(f.stem.split("__")[0].replace("ood_f", ""))
        d = pd.read_parquet(f)
        pc = per_country(d["y"].values, d["p"].values, d[DOMAIN].astype(str).values)
        for sname, cs in subsets.items():
            s = pc[pc[DOMAIN].isin(cs)]
            if not len(s):
                continue
            ok = s.dropna(subset=["auroc"])
            rows.append({"model": model, "feature_set": fset, "fold": fold,
                         "subset": sname, "n_countries": len(ok),
                         "macro_auroc": ok["auroc"].mean(),
                         "macro_auprc": ok["auprc"].mean(),
                         "macro_brier": s["brier"].mean(),
                         "macro_ece": s["ece"].mean()})
    res = pd.DataFrame(rows)
    save_csv(res, RESULTS / "quality_robustness_raw.csv")

    agg = (res.groupby(["feature_set", "subset", "model"])
           [["macro_auroc", "macro_auprc", "macro_brier", "macro_ece"]]
           .mean().reset_index())
    save_csv(agg, RESULTS / "quality_robustness.csv")
    print("\n=== MACRO-COUNTRY OOD AUROC BY LABEL-QUALITY SUBSET ===")
    for fs in agg.feature_set.unique():
        print(f"\n[{fs}]")
        piv = agg[agg.feature_set == fs].pivot(index="model", columns="subset",
                                               values="macro_auroc")
        print(piv.to_string())

    print("\n=== RANKING STABILITY (vs Full) ===")
    st = []
    for fs in agg.feature_set.unique():
        piv = agg[agg.feature_set == fs].pivot(index="model", columns="subset",
                                               values="macro_auroc")
        for s in piv.columns:
            if s == "Full" or piv[s].isna().all():
                continue
            common = piv[["Full", s]].dropna()
            if len(common) < 3:
                continue
            st.append({"feature_set": fs, "subset": s,
                       "spearman_vs_full": spearmanr(common["Full"], common[s])[0],
                       "kendall_tau_vs_full": kendalltau(common["Full"], common[s])[0],
                       "top1_same": common["Full"].idxmax() == common[s].idxmax()})
    stab = pd.DataFrame(st)
    save_csv(stab, RESULTS / "quality_ranking_stability.csv")
    print(stab.to_string(index=False))


if __name__ == "__main__":
    main()
