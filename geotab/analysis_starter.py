"""Starter for analysing this project's results without re-running anything.

Everything below reads files that are committed to the repository. You do not
need the census, a GPU, or the model libraries — just `requirements-light.txt`.

    pip install -r requirements-light.txt
    python analysis_starter.py
"""
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

RESULTS = Path(__file__).parent / "results"

# ---------------------------------------------------------------------------
# 1. The metric tables.  59 CSVs; TABLE_main.csv is the headline.
# ---------------------------------------------------------------------------
main = pd.read_csv(RESULTS / "TABLE_main.csv")
print("=== headline table (X_core) ===")
print(main[main.feature_set == "X_core"][
    ["model", "macro_auroc_iid", "macro_auroc_ood", "macro_ece_ood", "worst_auroc"]
].round(3).to_string(index=False))

# ---------------------------------------------------------------------------
# 2. Raw per-country predictions.  One file per (experiment, model, feature set).
#    Columns: country_iso3, y (true label), p (predicted probability).
#    Naming:  iid__<model>__<featureset>      IID test split
#             ood_f<k>__<model>__<featureset> country-held-out fold k
# ---------------------------------------------------------------------------
files = sorted(RESULTS.glob("preds/ood_f*__LightGBM__X_core.parquet"))
preds = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
print(f"\n=== {len(files)} OOD folds, {len(preds):,} predictions ===")

# ---------------------------------------------------------------------------
# 3. Compute whatever you like.  Countries are the unit of analysis here, so
#    metrics are averaged over countries rather than pooled over rows.
# ---------------------------------------------------------------------------
per_country = (preds.groupby("country_iso3", observed=True)
               .apply(lambda g: roc_auc_score(g.y, g.p) if g.y.nunique() == 2 else None)
               .dropna().rename("auroc").reset_index())
print(f"macro-country AUROC : {per_country.auroc.mean():.4f}")
print(f"worst country       : {per_country.auroc.min():.4f} "
      f"({per_country.loc[per_country.auroc.idxmin(), 'country_iso3']})")

print("\n=== five hardest held-out countries ===")
print(per_country.nsmallest(5, "auroc").round(3).to_string(index=False))

# ---------------------------------------------------------------------------
# 4. Join anything country-level: shift severity, label quality, folds, clusters.
# ---------------------------------------------------------------------------
sev = pd.read_csv(RESULTS / "country_shift_severity.csv")
joined = per_country.merge(sev, on="country_iso3")
print("\ncorrelation between AUROC and missingness distance: "
      f"{joined.auroc.corr(joined.d_missing_wmean, method='spearman'):+.3f}")

print("""
--------------------------------------------------------------------------
Ideas that need nothing beyond these files:
  * a different aggregate (median, worst-decile, population-weighted)
  * per-country calibration curves from y and p
  * a new statistical test across models on the same countries
  * better figures than ours
  * cross-check any number in the report against its source table
Note what you did in a short what_yourname_did.md at the repo root.
--------------------------------------------------------------------------""")
