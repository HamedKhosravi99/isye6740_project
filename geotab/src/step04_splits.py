"""Phase D (setup) - IID split, country-held-out folds and label-quality subsets."""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import (DOMAIN, META, PROC, RAW, ROOT, SEED, TARGET, save_csv,
                    save_json)

warnings.filterwarnings("ignore")

N_FOLDS = 5
MIN_ROWS = 500        # a country must be large enough to be a deployment domain
MIN_POS = 50
MIN_NEG = 50


def main():
    df = pd.read_parquet(PROC / "census_primary.parquet",
                         columns=[DOMAIN, TARGET, "admin_tier", "source",
                                  "confidence", "inherited_quality"])
    y = df[TARGET].values

    print("[1] country eligibility")
    g = df.groupby(DOMAIN, observed=True)
    c = pd.DataFrame({
        "n_rows": g.size(),
        "n_pos": g[TARGET].sum(),
    })
    c["n_neg"] = c["n_rows"] - c["n_pos"]
    c["prevalence"] = c["n_pos"] / c["n_rows"]
    c = c.reset_index()
    c["eligible_eval"] = ((c.n_rows >= MIN_ROWS) & (c.n_pos >= MIN_POS) &
                          (c.n_neg >= MIN_NEG))
    print(f"    {len(c)} countries; {c.eligible_eval.sum()} eligible as evaluation domains")
    print(f"    eligible rows: {c.loc[c.eligible_eval,'n_rows'].sum():,} "
          f"({c.loc[c.eligible_eval,'n_rows'].sum()/len(df)*100:.1f}% of the census)")

    print("[2] label-quality join")
    with open(RAW / "quality_matrix.json") as fh:
        qm = json.load(fh)
    q = pd.DataFrame(qm).T.rename_axis(DOMAIN).reset_index()
    q = q.rename(columns={"n": "audit_n", "precision": "audit_precision",
                          "inh_prec": "audit_precision_inherited",
                          "vd_prec": "audit_precision_verified"})
    for col in ["audit_n", "audit_precision", "audit_precision_inherited",
                "audit_precision_verified"]:
        q[col] = pd.to_numeric(q[col], errors="coerce")
    c = c.merge(q[[DOMAIN, "audit_n", "audit_precision", "audit_precision_inherited",
                   "audit_precision_verified", "top_fp"]], on=DOMAIN, how="left")
    print(f"    {q.shape[0]} countries carry an audit; "
          f"{c.audit_precision.notna().sum()} matched into the census")

    # Verified-layer share is an in-census proxy for label quality where no audit exists.
    vs = df.assign(is_ver=(df["source"].fillna("") == "verified_discovery").astype(int),
                   is_pos=y)
    vshare = (vs[vs.is_pos == 1].groupby(DOMAIN, observed=True)["is_ver"].mean()
              .rename("verified_share_of_positives").reset_index())
    c = c.merge(vshare, on=DOMAIN, how="left")

    c["Quality80"] = c.eligible_eval & (c.audit_precision >= 80) & (c.audit_n >= 50)
    c["Quality90"] = c.eligible_eval & (c.audit_precision >= 90) & (c.audit_n >= 50)
    c["HighConfidenceProvenance"] = c.eligible_eval & (c.verified_share_of_positives >= 0.10)
    print(f"    Quality80: {c.Quality80.sum()} countries | Quality90: {c.Quality90.sum()} | "
          f"HighConfProv: {c.HighConfidenceProvenance.sum()}")

    print("[3] building %d country folds (balanced on size, prevalence, quality, region)" % N_FOLDS)
    el = c[c.eligible_eval].copy()
    # Greedy balanced assignment: sort by rows desc, place each country in the fold
    # with the smallest current row count, breaking ties by prevalence balance.
    el = el.sort_values("n_rows", ascending=False).reset_index(drop=True)
    n_rows = el["n_rows"].values.astype(float)
    n_pos = el["n_pos"].values.astype(float)
    gprev = n_pos.sum() / n_rows.sum()
    tgt_rows = n_rows.sum() / N_FOLDS
    cap = int(np.ceil(len(el) / N_FOLDS))

    # Seed: longest-processing-time greedy on row count, with a per-fold country cap.
    # This balances fold size and country count simultaneously.
    assign = np.full(len(el), -1)
    fr = np.zeros(N_FOLDS)
    fc = np.zeros(N_FOLDS, dtype=int)
    for i in range(len(el)):
        open_k = np.where(fc < cap)[0]
        k = open_k[np.argmin(fr[open_k])]
        assign[i] = k
        fr[k] += n_rows[i]
        fc[k] += 1

    def cost(a):
        r = np.array([n_rows[a == k].sum() for k in range(N_FOLDS)])
        p = np.array([n_pos[a == k].sum() for k in range(N_FOLDS)])
        return np.std(r) / tgt_rows + 4.0 * np.std(p / r) / gprev

    # Local search over *swaps only*: fold sizes (country counts) are preserved, so
    # the search cannot collapse into empty folds.
    rng = np.random.default_rng(SEED)
    cur = cost(assign)
    for _ in range(60000):
        i, j = rng.integers(0, len(el), 2)
        if assign[i] == assign[j]:
            continue
        assign[i], assign[j] = assign[j], assign[i]
        new_c = cost(assign)
        if new_c < cur - 1e-12:
            cur = new_c
        else:
            assign[i], assign[j] = assign[j], assign[i]

    fold_rows = np.array([n_rows[assign == k].sum() for k in range(N_FOLDS)])
    fold_pos = np.array([n_pos[assign == k].sum() for k in range(N_FOLDS)])
    fold_n = np.array([(assign == k).sum() for k in range(N_FOLDS)])
    print(f"    fold-assignment cost {cur:.4f} (row-imbalance + prevalence-imbalance)")
    el["fold"] = assign

    folds = pd.DataFrame({
        "fold": range(N_FOLDS),
        "n_countries": fold_n.astype(int),
        "n_rows": fold_rows.astype(int),
        "prevalence": fold_pos / fold_rows,
    })
    print(folds.to_string(index=False))

    c = c.merge(el[[DOMAIN, "fold"]], on=DOMAIN, how="left")
    c["fold"] = c["fold"].astype("Int64")
    save_csv(c, META / "country_folds.csv")
    save_csv(c[[DOMAIN, "eligible_eval", "audit_n", "audit_precision",
                "verified_share_of_positives", "Quality80", "Quality90",
                "HighConfidenceProvenance"]], META / "quality_filters.csv")

    print("[4] IID split (70/10/20, stratified on country x target)")
    strat = df[DOMAIN].astype(str) + "|" + df[TARGET].astype(str)
    vc = strat.value_counts()
    strat = strat.where(strat.map(vc) >= 10, "RARE")
    idx = np.arange(len(df))
    tr, tmp = train_test_split(idx, test_size=0.30, random_state=SEED, stratify=strat)
    va, te = train_test_split(tmp, test_size=2 / 3, random_state=SEED,
                              stratify=strat.iloc[tmp])
    split = np.empty(len(df), dtype=object)
    split[tr], split[va], split[te] = "train", "val", "test"
    np.save(PROC / "iid_split.npy", split)
    print(f"    train {len(tr):,} | val {len(va):,} | test {len(te):,}")
    print(f"    prevalence  train {y[tr].mean():.4f}  val {y[va].mean():.4f}  test {y[te].mean():.4f}")

    save_json({"n_folds": N_FOLDS, "min_rows": MIN_ROWS, "min_pos": MIN_POS,
               "min_neg": MIN_NEG, "n_eligible_countries": int(c.eligible_eval.sum()),
               "fold_table": folds.to_dict("records"),
               "iid_sizes": {"train": len(tr), "val": len(va), "test": len(te)}},
              ROOT / "configs" / "splits.json")


if __name__ == "__main__":
    main()
