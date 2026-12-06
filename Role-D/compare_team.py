"""GAT (3 seeds) against the best with-space model of the other families at 6 h, on the same
2022 test_common rows — paired weekly block bootstrap from the shared scorer.

    python Role-D/compare_team.py [dir with the other teams' files]   (default: results/preds)

Other files: hgb_both (Role A, 3 seeds), lgbm_nearest (Role B, 3 seeds),
transformer_spatial (Role C, seed 0 only, so GAT seed 0 is used against it).
Writes Role-D/results/gat_vs_team_H6.csv.
"""
import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from src.score import compare   # noqa: E402

P = HERE.parent / "results" / "preds"
E = Path(sys.argv[1]) if len(sys.argv) > 1 else P
gat = [str(P / f"gnn_gat__H6__test_common__s{s}.parquet") for s in (0, 1, 2)]
pairs = {"boosted trees (A, nearby+statewide)": [str(E / f"hgb_both__H6__test_common__s{s}.parquet") for s in (0, 1, 2)],
         "LightGBM (B, 5 nearest)": [str(E / f"lgbm_nearest__H6__test_common__s{s}.parquet") for s in (0, 1, 2)],
         "transformer (C, spatial attention)": str(E / "transformer_spatial__H6__test_common__s0.parquet")}
rows = []
for name, b in pairs.items():
    a = gat if isinstance(b, list) else gat[:1]
    c = compare(a, b)
    for m in ("brier", "rmse", "auroc", "auprc"):
        if m in c.index and pd.notna(c.loc[m, "b"]):
            r = c.loc[m]
            rows.append(dict(vs=name, metric=m, gat=r["a"], other=r["b"], pct=100 * r["diff"] / r["b"],
                             lo=r["ci_low"], hi=r["ci_high"], p=r["p"]))
    print(name, "done", flush=True)
d = pd.DataFrame(rows)
(HERE / "results").mkdir(exist_ok=True)
d.to_csv(HERE / "results" / "gat_vs_team_H6.csv", index=False)
print(d.round(4).to_string(index=False))
