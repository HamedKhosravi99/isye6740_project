"""Score the Role D graph models on the 2022 test_common rows with the shared scorer.

    python Role-D/score_gnn.py [horizon ...]        (default: 6)

For each horizon: every variant's scores (seeds averaged), then each graph against the
no-graph control and the graphs against each other — paired weekly block bootstrap, Holm over
the "graph vs control" contrasts per horizon and metric. Writes results/gnn_scores_H<h>.csv
and results/gnn_compare_H<h>.csv.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from src.score import compare, holm, score   # noqa: E402

PREDS = ROOT / "results" / "preds"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
VARIANTS = ["own", "gcn", "gcn-wind", "gat"]
CONTRASTS = [("gcn", "own"), ("gcn-wind", "own"), ("gat", "own"),
             ("gcn-wind", "gcn"), ("gat", "gcn")]
METRICS = ["brier", "rmse", "auroc", "auprc", "ece"]


def files(v, h):
    return sorted(str(p) for p in PREDS.glob(f"gnn_{v}__H{h}__test_common__s*.parquet"))


def main(horizons):
    srows, crows = [], []
    for h in horizons:
        have = {v: files(v, h) for v in VARIANTS if files(v, h)}
        for v, f in have.items():
            s = score(f).summary
            srows.append({"horizon": h, "variant": v, "seeds": len(f),
                          **{m: s.loc[m, "value"] if m in s.index else np.nan for m in METRICS}})
        for a, b in CONTRASTS:
            if a in have and b in have:
                a_seeds = [Path(file).stem.rsplit("_s",1) [-1] for file in have [a]]
                b_seeds = [Path(file).stem.rsplit("__s", 1)[-1] for file in have[b]]
                if a_seeds != b_seeds:
                    raise ValueError(
                        f"H{h}: {a} has seeds {a_seeds}, but {b} has seeds {b_seeds}"
                    )
                n = len(a_seeds)
                c = compare(have[a], have[b])
                for m in METRICS:
                    if m in c.index:
                        r = c.loc[m]
                        crows.append({"horizon": h, "a": a, "b": b, "seeds": n, "metric": m,
                                      "a_val": r["a"], "b_val": r["b"], "diff": r["diff"],
                                      "pct": 100 * r["diff"] / r["b"], "lo": r["ci_low"],
                                      "hi": r["ci_high"], "p": r["p"], "better": r["better"]})
    S, C = pd.DataFrame(srows), pd.DataFrame(crows)
    if len(C):
        C["p_holm"] = np.nan
        pre = C.b.eq("own")
        for (h, m), g in C[pre].groupby(["horizon", "metric"]):
            C.loc[g.index, "p_holm"] = holm(g.p.to_numpy())
    tag = "_".join(f"H{h}" for h in horizons)
    S.to_csv(OUT / f"gnn_scores_{tag}.csv", index=False)
    C.to_csv(OUT / f"gnn_compare_{tag}.csv", index=False)
    pd.set_option("display.width", 200)
    print(S.round(4).to_string(index=False))
    print(C[C.metric.isin(["brier", "rmse", "auroc", "auprc"])].round(4).to_string(index=False))


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]] or [6])
