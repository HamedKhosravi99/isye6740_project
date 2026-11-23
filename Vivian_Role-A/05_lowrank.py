"""Low-rank model: forecast a few EOF score series, reconstruct all 159 counties.

    python Vivian_Role-A/05_lowrank.py            # validation: selection, then all horizons
    python Vivian_Role-A/05_lowrank.py --test     # test_common, once, after 07_freeze.py

State: the leading r EOF scores of the hourly rain field (mm) and the leading m EOF scores of
the non-precipitation state. Dynamics: a VAR(p) iterated H steps ("iter" — a linear dynamical
system), or one regression straight to the H-hour sum of the rain scores ("direct"). The
forecast scores times the EOF patterns give every county's total, so the forecast field has
rank r. Control: glm_own (own history only).

Selection on validation, amount RMSE at 6 h, over r ∈ {5, 10, 20}, m ∈ {0, 10}, p ∈ {1, 3, 6},
kind ∈ {iter, direct}; written to results/lowrank_selected.json. Also reported: the "oracle"
— the totals rebuilt from the TRUE future scores — which is the floor any rank-r forecast can
reach, however good its dynamics.

Prediction files: lowrank_var__H*__<split>.parquet.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from common import RESULTS, data, log, read_json, require_frozen, save, score_row, write_json
from models import lowrank_fit, lowrank_oracle, lowrank_predict

GRID = [(r, m, p, kind) for r in (5, 10, 20) for m in (0, 10) for p in (1, 3, 6)
        for kind in ("iter", "direct")]


def county_rmse(mu, y) -> float:
    """RMSE per county, then averaged (the shared scorer's aggregation)."""
    return float(np.sqrt(((mu - y) ** 2).mean(0)).mean())


def select():
    y = data.load("val", 6)["y_total"]
    rows = []
    for r, m, p, kind in GRID:
        model = lowrank_fit(6, r=r, m=m, p=p, kind=kind, readout=False)
        _, _, mu = lowrank_predict(model, "val")
        rows.append({"r": r, "m": m, "p": p, "kind": kind,
                     "rmse": county_rmse(np.maximum(mu, 0), y)})
    df = pd.DataFrame(rows).sort_values("rmse")
    df.to_csv(RESULTS / "lowrank_selection_val.csv", index=False)
    print(df.head(8).to_string(index=False))
    best = df.iloc[0]
    write_json(RESULTS / "lowrank_selected.json", {
        "r": int(best["r"]), "m": int(best["m"]), "p": int(best["p"]), "kind": str(best["kind"]),
        "val_rmse_6h": float(best["rmse"]),
        "rule": "lowest validation RMSE at 6 h (per county, then averaged) on the grid"})
    # the truncation floor: perfect knowledge of the future scores
    orows = []
    for h in data.HORIZONS:
        yh = data.load("val", h)["y_total"]
        for r in (1, 3, 5, 10, 20, 50):
            orows.append({"horizon": h, "r": r,
                          "oracle_rmse": county_rmse(np.maximum(lowrank_oracle(h, r, "val"), 0), yh)})
    pd.DataFrame(orows).to_csv(RESULTS / "lowrank_oracle_val.csv", index=False)
    print(pd.DataFrame(orows).pivot(index="r", columns="horizon", values="oracle_rmse").round(3))


def main(split: str):
    require_frozen(split)
    if split == "val":
        select()
    s = read_json(RESULTS / "lowrank_selected.json")
    rows = []
    for h in data.HORIZONS:
        model = lowrank_fit(h, r=s["r"], m=s["m"], p=s["p"], kind=s["kind"])
        d, prob, mu = lowrank_predict(model, split)
        save(d, prob, mu, "lowrank", "var")
        rows.append({**score_row("lowrank", "var", h, split), "n_params": model["n_params"]})
        log(f"H={h}: Brier {rows[-1]['brier']:.4f}  RMSE {rows[-1]['rmse']:.3f}")
    pd.DataFrame(rows).to_csv(RESULTS / f"lowrank_scores_{split}.csv", index=False)


if __name__ == "__main__":
    main("test_common" if "--test" in sys.argv else "val")
