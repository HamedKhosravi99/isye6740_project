"""Every metric, + nearest vs own-only LightGBM, 1-24 h, on test_common (3 seeds), with Holm
over the 30 tests. Writes Hamed_Role-B/results/test_metric_grid.csv.

    PYTHONPATH=Hamed_Role-B/report/scripts:. python3 Hamed_Role-B/report/scripts/metric_grid.py

h5shim is only needed where xarray has no netCDF engine; it reads the same file with h5py.
"""
try:
    import h5shim  # noqa: F401
except ImportError:
    pass
from pathlib import Path
import pandas as pd
from src import score

P = Path("results/preds")
METRICS = ["brier", "auroc", "auprc", "ece", "rmse", "mae"]
HIGHER = {"auroc", "auprc"}
rows = []
for h in (1, 3, 6, 12, 24):
    a = [P / f"lgbm_nearest__H{h}__test_common__s{s}.parquet" for s in range(3)]
    b = [P / f"lgbm_own__H{h}__test_common__s{s}.parquet" for s in range(3)]
    c = score.compare(a, b)
    for m in METRICS:
        r = c.loc[m]
        gain = (r["diff"] / r["b"]) * (1 if m in HIGHER else -1) * 100
        rows.append({"horizon": h, "metric": m, "nearest": r["a"], "own": r["b"],
                     "diff": r["diff"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                     "p": r["p"], "pct_improvement": gain})
out = pd.DataFrame(rows)
out["p_holm30"] = score.holm(out["p"].to_numpy())
out.to_csv("Hamed_Role-B/results/test_metric_grid.csv", index=False)
print(out.pivot(index="metric", columns="horizon", values="pct_improvement").round(1))
print(out.pivot(index="metric", columns="horizon", values="p_holm30").round(3))
