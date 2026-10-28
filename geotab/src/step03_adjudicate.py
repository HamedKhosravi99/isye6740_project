"""Phase B (cont.) - adjudicate the statistically flagged survivors and freeze X_core / X_context.

Three diagnostics decide the borderline cases:
  D1  country-constancy   - is the feature just a country label in disguise?
  D2  stratum-determinacy - is a feature's missingness fixed by (country, tier),
                            i.e. a coverage artefact of the enrichment layer rather
                            than a row-level trace of the outcome?
  D3  residual within-stratum leakage - does the feature still separate the classes
                            *inside* a (country, tier) cell, which post-outcome
                            leakage would, but a coverage artefact would not?
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import DOMAIN, META, PROC, ROOT, SEED, TARGET, save_csv, save_json
from features import build_features, feature_sets

warnings.filterwarnings("ignore")


def within_stratum_auc(y, score, strata, min_n=200):
    """Macro AUROC computed inside (country, tier) cells."""
    d = pd.DataFrame({"y": y, "s": score, "g": strata}).dropna(subset=["s"])
    out = []
    for _, sub in d.groupby("g", observed=True):
        if len(sub) >= min_n and sub["y"].nunique() == 2:
            out.append(roc_auc_score(sub["y"], sub["s"]))
    return float(np.mean(out)) if out else np.nan, len(out)


def main():
    df = build_features(pd.read_parquet(PROC / "census_primary.parquet"))
    y = df[TARGET].values.astype(int)
    stratum = df[DOMAIN].astype("string") + "|" + df["admin_tier"].astype("string")

    fs = feature_sets()
    cand = sorted(set(fs["context"]["num"]) | set(fs["context"]["cat"]))

    print("=== D1  country-constancy of candidate features ===")
    rows = []
    g = df.groupby(DOMAIN, observed=True)
    for c in cand:
        nun = g[c].nunique(dropna=False)
        rows.append({"column": c,
                     "mean_values_per_country": float(nun.mean()),
                     "pct_countries_constant": float((nun <= 1).mean() * 100)})
    d1 = pd.DataFrame(rows).sort_values("mean_values_per_country")
    print(d1.head(14).to_string(index=False))

    print("\n=== D2  is missingness fixed by (country, tier)? ===")
    rows = []
    for c in ["population", "ghs_pop_2020", "n_cells", "pop_res_m", "smod_class",
              "urbanisation", "national_code_scheme", "lat", "admin_parent",
              "wikidata_qid", "geonames_id", "national_code"]:
        if c not in df.columns:
            continue
        m = df[c].isna().astype(int)
        cell = pd.DataFrame({"m": m, "g": stratum}).groupby("g", observed=True)["m"]
        # share of rows sitting in a cell that is 100% missing or 100% observed
        det = cell.transform(lambda s: s.mean() in (0.0, 1.0))
        rows.append({"column": c,
                     "missing_pct": float(m.mean() * 100),
                     "pct_rows_in_determined_cell": float(det.mean() * 100),
                     "missingness_auroc_global": float(roc_auc_score(y, -m)),
                     "missingness_auroc_within_stratum":
                         within_stratum_auc(y, -m.values, stratum)[0]})
    d2 = pd.DataFrame(rows)
    print(d2.to_string(index=False))

    print("\n=== D3  residual within-(country,tier) separation of surviving features ===")
    rows = []
    for c in cand:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            sc = pd.to_numeric(s, errors="coerce").astype(float).values
        else:
            # rank categories by *global* target rate, then score within stratum
            enc = pd.DataFrame({"v": s.astype("string"), "y": y}).groupby("v")["y"].mean()
            sc = s.astype("string").map(enc).astype(float).values
        a_glob = (roc_auc_score(y[~np.isnan(sc)], sc[~np.isnan(sc)])
                  if np.isfinite(sc).sum() > 1000 and len(np.unique(sc[~np.isnan(sc)])) > 1
                  else np.nan)
        a_str, ncell = within_stratum_auc(y, sc, stratum)
        rows.append({"column": c, "auroc_global": a_glob,
                     "auroc_within_stratum": a_str, "n_cells": ncell})
    d3 = pd.DataFrame(rows).sort_values("auroc_within_stratum", ascending=False)
    print(d3.to_string(index=False))

    print("\n=== D2b within-stratum missingness AUROC for every candidate ===")
    rows = []
    for c in cand:
        m = df[c].isna().astype(int)
        if m.mean() in (0.0, 1.0):
            rows.append({"column": c, "miss_auroc_global": np.nan,
                         "miss_auroc_within_stratum": np.nan,
                         "pct_rows_in_determined_cell": 100.0})
            continue
        cell = pd.DataFrame({"m": m, "g": stratum}).groupby("g", observed=True)["m"]
        det = cell.transform(lambda s: s.mean() in (0.0, 1.0))
        rows.append({"column": c,
                     "miss_auroc_global": float(roc_auc_score(y, -m)),
                     "miss_auroc_within_stratum": within_stratum_auc(y, -m.values, stratum)[0],
                     "pct_rows_in_determined_cell": float(det.mean() * 100)})
    d2b = pd.DataFrame(rows)

    adj = (d1.merge(d2b, on="column", how="outer")
             .merge(d3, on="column", how="outer"))

    # observed-fraction / variance bookkeeping
    adj["observed_frac"] = [float(df[c].notna().mean()) for c in adj["column"]]
    adj["n_unique_observed"] = [int(df[c].nunique(dropna=True)) for c in adj["column"]]

    # ------------------------------------------------- adjudication rules ----
    # Rule V  near-zero information: fewer than two observed values, or observed
    #         on fewer than 0.5% of rows.
    # Rule S  domain proxy: constant within country in >= 90% of countries, so the
    #         feature is a description of the domain rather than of the unit and
    #         would smuggle the held-out country back in as a predictor.
    # Rule R  residual missingness leakage: the missingness indicator still
    #         separates the classes inside a (country, tier) cell at AUROC >= 0.60,
    #         i.e. it traces the discovery instrument at row level rather than the
    #         stratum-level coverage of an independent enrichment layer.
    RULE_S_T, RULE_R_T, RULE_V_T = 90.0, 0.60, 0.005
    adj["rule_V_drop"] = (adj["n_unique_observed"] < 2) | (adj["observed_frac"] < RULE_V_T)
    adj["rule_S_domain_proxy"] = adj["pct_countries_constant"].fillna(0) >= RULE_S_T
    adj["rule_R_missing_leak"] = adj["miss_auroc_within_stratum"].fillna(0.5) >= RULE_R_T

    DROP_REDUNDANT = ["population", "ghs_pop_2020", "n_cells", "admin_tier",
                      "tier_rel_depth", "urbanisation", "has_parent_qid",
                      "has_admin_parent", "rollup_into_claimant"]
    DROP_COUNTRY_LABEL = ["osm_assigned_iso3", "contested_claimants",
                          "contested_territory", "contested_basis"]
    adj["drop_redundant"] = adj["column"].isin(DROP_REDUNDANT)
    adj["drop_country_label"] = adj["column"].isin(DROP_COUNTRY_LABEL)

    dropped = set(adj.loc[adj["rule_V_drop"] | adj["drop_redundant"] |
                          adj["drop_country_label"], "column"])
    demoted = set(adj.loc[adj["rule_S_domain_proxy"] | adj["rule_R_missing_leak"],
                          "column"]) - dropped

    def final_role(c):
        if c in dropped:
            return "DROP"
        if c in demoted:
            return "X_CONTEXT"
        return "X_CORE" if c in set(fs["core"]["num"]) | set(fs["core"]["cat"]) else "X_CONTEXT"

    adj["final_set"] = [final_role(c) for c in adj["column"]]
    save_csv(adj, META / "adjudication_diagnostics.csv")

    print(adj[["column", "pct_countries_constant", "miss_auroc_within_stratum",
               "auroc_within_stratum", "rule_V_drop", "rule_S_domain_proxy",
               "rule_R_missing_leak", "final_set"]]
          .sort_values(["final_set", "column"]).to_string(index=False))

    is_num = {c: (pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]))
              for c in cand}
    core_num = [c for c in fs["core"]["num"] if final_role(c) == "X_CORE"]
    core_cat = [c for c in fs["core"]["cat"] if final_role(c) == "X_CORE"]
    ctx_all = [c for c in cand if final_role(c) in ("X_CORE", "X_CONTEXT")]
    ctx_num = [c for c in ctx_all if is_num[c]]
    ctx_cat = [c for c in ctx_all if not is_num[c]]

    frozen = {
        "X_core": {"numeric": core_num, "categorical": core_cat},
        "X_context": {"numeric": ctx_num, "categorical": ctx_cat},
        "dropped_redundant": DROP_REDUNDANT,
        "dropped_country_label": DROP_COUNTRY_LABEL,
        "dropped_rule_V": sorted(adj.loc[adj["rule_V_drop"], "column"]),
        "demoted_rule_S_domain_proxy": sorted(
            set(adj.loc[adj["rule_S_domain_proxy"], "column"]) - dropped),
        "demoted_rule_R_missing_leak": sorted(
            set(adj.loc[adj["rule_R_missing_leak"], "column"]) - dropped),
        "thresholds": {"rule_S_pct_countries_constant": RULE_S_T,
                       "rule_R_within_stratum_missingness_auroc": RULE_R_T,
                       "rule_V_min_observed_frac": RULE_V_T},
        "domain": DOMAIN,
        "target": TARGET,
    }
    save_json(frozen, ROOT / "configs" / "features.json")

    print("\n=== FROZEN FEATURE SETS ===")
    print(f"X_core    : {len(core_num)} numeric + {len(core_cat)} categorical")
    print("   num:", core_num)
    print("   cat:", core_cat)
    print(f"X_context : {len(ctx_num)} numeric + {len(ctx_cat)} categorical")
    print("   extra:", sorted(set(ctx_num + ctx_cat) - set(core_num + core_cat)))


if __name__ == "__main__":
    main()
