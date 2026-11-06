"""Stage 1c — LightGBM at every horizon: all three variants × H = 1, 3, 12, 24 × 3 seeds.

    python Hamed_Role-B/01b_lgbm_horizons.py        # after 01_lgbm_val.py

Each variant keeps the configuration selected at H = 6; the number of trees is re-chosen by
early stopping on val at each horizon (the same procedure for every variant). Every variant
runs at every horizon, so "which mechanism, at which horizon" is answered directly, with no
best-variant selection step. Validation only.
"""
from __future__ import annotations

import pandas as pd

from common import RESULTS, SEEDS, VARIANTS, Timer, features, fit_lgbm, log, read_json, save
from src.score import PRED_DIR, compare

HORIZONS = (1, 3, 12, 24)


def main():
    sel = read_json(RESULTS / "lgbm_selected.json")
    for h in HORIZONS:
        for v in VARIANTS:
            tr, va = features("train", h, v), features("val", h, v)
            for seed in SEEDS:
                if (PRED_DIR / f"lgbm_{v}__H{h}__val__s{seed}.parquet").exists():
                    continue
                t = Timer()
                _, p, _, _ = fit_lgbm(tr["Xn"], tr["y_occ"], va["Xn"], va["y_occ"],
                                      sel[v]["occ"]["config"], "occ", seed=seed)
                _, mu, _, _ = fit_lgbm(tr["Xn"], tr["y_total"], va["Xn"], va["y_total"],
                                       sel[v]["amount"]["config"], "amount", seed=seed)
                path = save(va, p, mu, "lgbm", v, seed)
                log(f"{path.name} ({t})")
    rows = []
    for h in (1, 3, 6, 12, 24):
        files = {v: sorted(PRED_DIR.glob(f"lgbm_{v}__H{h}__val__s*.parquet")) for v in VARIANTS}
        for a, b in (("nearest", "own"), ("upwind", "own"), ("upwind", "nearest")):
            c = compare(files[a], files[b]).drop(columns="use").reset_index()
            c.insert(0, "contrast", f"{a} - {b}")
            c.insert(0, "horizon", h)
            rows.append(c)
    out = pd.concat(rows)
    out.to_csv(RESULTS / "lgbm_val_compare_horizons.csv", index=False)
    log("val contrasts by horizon (Brier):\n" + out.query("metric == 'brier'")[
        ["horizon", "contrast", "diff", "ci_low", "ci_high", "p"]].to_string(
        index=False, float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    main()
