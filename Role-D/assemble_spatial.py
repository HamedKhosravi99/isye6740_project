"""Join the five held-out-county pieces of each variant into one RQ3 prediction file
(split="spatial"), checked by the shared validator, then score it next to the same model's
usual test_common file.

    python Role-D/assemble_spatial.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from src.score import pred_path, score, validate   # noqa: E402

rows = []
for v in ("own", "gcn", "gcn-wind", "gat"):
    pieces = [HERE / "runs" / f"{v}_H6_s0_f{k}" / "spatial-piece.parquet" for k in range(5)]
    if not all(p.exists() for p in pieces):
        print(v, "missing pieces:", [p.parent.name for p in pieces if not p.exists()])
        continue
    f = pd.concat([pd.read_parquet(p) for p in pieces], ignore_index=True)
    validate(f, 6, "spatial")
    out = pred_path("gnn", v, 6, "spatial", 0)
    f.to_parquet(out, index=False, compression="zstd")
    held = score(str(out)).summary["value"]
    usual = score(str(pred_path("gnn", v, 6, "test_common", 0))).summary["value"]
    for m in ("brier", "rmse", "auroc", "auprc"):
        rows.append({"variant": v, "metric": m, "held_out": held[m], "usual": usual[m],
                     "pct": 100 * (held[m] - usual[m]) / usual[m]})
    print(out.name, "ok", flush=True)
R = pd.DataFrame(rows)
(HERE / "results").mkdir(exist_ok=True)
R.to_csv(HERE / "results" / "gnn_spatial_holdout.csv", index=False)
print(R.round(4).to_string(index=False))
