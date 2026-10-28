"""Are the context-selection differences real?

Countries are the evaluation units, so every comparison is a paired test over
countries against the RandomGlobal reference, bootstrapped over countries and
Holm-corrected within each model.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import DOMAIN, RESULTS, SEED, save_csv

warnings.filterwarnings("ignore")
N_BOOT = 10_000
REFERENCE = "RandomGlobal"


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, (m - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def main():
    fs = [f for f in sorted(RESULTS.glob("tfm_retrieval*.csv"))]
    if not fs:
        print("no retrieval results")
        return
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d = d[d.get("status", "ok") == "ok"].dropna(subset=["auroc"])
    rng = np.random.default_rng(SEED)

    rows = []
    for model, g in d.groupby("model"):
        piv = g.pivot_table(index=DOMAIN, columns="context_method", values="auroc")
        if REFERENCE not in piv.columns:
            continue
        for meth in piv.columns:
            if meth == REFERENCE:
                continue
            pair = piv[[REFERENCE, meth]].dropna()
            if len(pair) < 8:
                continue
            diff = (pair[meth] - pair[REFERENCE]).values
            try:
                _, pv = wilcoxon(pair[meth], pair[REFERENCE])
            except ValueError:
                continue
            bs = diff[rng.integers(0, len(diff), size=(N_BOOT, len(diff)))].mean(1)
            rows.append({"model": model, "context_method": meth,
                         "reference": REFERENCE, "n_countries": len(pair),
                         "mean_diff": float(diff.mean()),
                         "median_diff": float(np.median(diff)),
                         "ci_lo": float(np.percentile(bs, 2.5)),
                         "ci_hi": float(np.percentile(bs, 97.5)),
                         "wilcoxon_p": float(pv)})
    t = pd.DataFrame(rows)
    if not len(t):
        print("nothing to test")
        return
    for model, g in t.groupby("model"):
        t.loc[g.index, "p_holm"] = holm(g["wilcoxon_p"].values)
    t["significant_holm_05"] = t["p_holm"] < 0.05
    t = t.sort_values(["model", "mean_diff"], ascending=[True, False])
    save_csv(t, RESULTS / "retrieval_paired_tests.csv")
    print("=== paired country-level tests vs RandomGlobal (Holm-corrected) ===")
    print(t.round(4).to_string(index=False))
    n_sig = int(t.significant_holm_05.sum())
    print(f"\n{n_sig} of {len(t)} comparisons differ significantly from "
          f"{REFERENCE} after Holm correction.")


if __name__ == "__main__":
    main()
