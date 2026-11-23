"""Quick baselines — the floor every model has to clear (validation).

    python Vivian_Role-A/01_baselines.py            # validation
    python Vivian_Role-A/01_baselines.py --test     # test_common, once, after 07_freeze.py

persistence        the total of the last H hours (src/baselines.py)
persistence24      the total over the same clock window one day earlier
climatology        per county, month and UTC hour, from the train split (src/baselines.py)
rate               H × the last hour (Lagrangian persistence with no motion)
lagrangian         the last hourly field moved downwind with α × the 10 m wind; α is chosen
                   here on validation (amount RMSE at 6 h) and written to
                   results/baseline_selected.json

Writes results/preds/baseline_*__H*__<split>.parquet and results/baselines_scores_<split>.csv.
"""
from __future__ import annotations

import pandas as pd

import sys

from common import RESULTS, S, data, log, read_json, require_frozen, score_row, write_json
from models import baseline_predictions, lagrangian

ALPHAS = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0)


def select_alpha():
    # α for Lagrangian persistence: one value for all horizons, chosen at 6 h on validation
    d6 = data.load("val", 6)
    rows = []
    for a in (0.0,) + ALPHAS:
        mu = lagrangian(d6, a)
        f = S.to_frame(d6, (mu > d6["threshold_mm"]).astype("float32"), mu)
        s = S.score(f, horizon=6, split="val", n_boot=200).summary["value"]
        rows.append({"alpha": a, "rmse": s["rmse"], "brier": s["brier"], "auroc": s["auroc"]})
        log(f"lagrangian alpha={a:g}  rmse {s['rmse']:.4f}  brier {s['brier']:.4f}")
    tune = pd.DataFrame(rows)
    tune.to_csv(RESULTS / "baseline_lagrangian_alpha_val.csv", index=False)
    alpha = float(tune.loc[tune["alpha"] > 0].sort_values("rmse")["alpha"].iloc[0])
    write_json(RESULTS / "baseline_selected.json",
               {"lagrangian_alpha": alpha, "rule": "lowest validation RMSE at 6 h among alpha > 0"})
    log(f"selected alpha = {alpha:g}")


def main(split: str):
    require_frozen(split)
    if split == "val":
        select_alpha()
    alpha = read_json(RESULTS / "baseline_selected.json")["lagrangian_alpha"]
    out = []
    for h in data.HORIZONS:
        d = data.load(split, h)
        for name, (p, mu) in baseline_predictions(d, alpha).items():
            S.save_predictions(d, p, mu, family="baseline", variant=name)
            out.append(score_row("baseline", name, h, split))
        log(f"H={h} done")
    df = pd.DataFrame(out)
    df.to_csv(RESULTS / f"baselines_scores_{split}.csv", index=False)
    print(df.pivot(index="variant", columns="horizon", values="rmse").round(3).to_string())
    print(df.pivot(index="variant", columns="horizon", values="brier").round(4).to_string())


if __name__ == "__main__":
    main("test_common" if "--test" in sys.argv else "val")
