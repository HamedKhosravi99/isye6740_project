"""N4 contrast with one fixed boosted-tree model: own · + local · + global · + both.

    python Vivian_Role-A/06_n4_boosted.py              # validation: train, save models, predict val
    python Vivian_Role-A/06_n4_boosted.py --test       # test_common from the saved models, once
    python Vivian_Role-A/06_n4_boosted.py --spatial    # RQ4: five spatial folds, 6 h, seed 0

The model is scikit-learn's histogram gradient boosting with ONE configuration for every
feature set (common.HGB) — nothing is tuned per variant, so a difference between variants is a
difference in inputs. Only the number of trees adapts, by early stopping on the validation
split. A classifier gives p_occ, a squared-error regressor the amount.

Prediction files (family "hgb"):
  hgb_own, hgb_local, hgb_global, hgb_both      every horizon, 3 seeds
  hgb_regime, hgb_state, hgb_grain              own + one part of "global"        (6 h, seed 0)
  hgb_rainonly, hgb_rainonly-regime, hgb_rainonly-state   regime-vs-raw ladder   (6 h, seed 0)

Run it in its own process (pass horizons to split the work: `06_n4_boosted.py 1 3`).
"""
from __future__ import annotations

import sys
import time

import joblib
import numpy as np
import pandas as pd

from common import (HGB, MODELS, N4_CORE, RESULTS, SEEDS, data, design, fit_hgb, log,
                    predict_hgb, read_json, require_frozen, save, variant_columns, write_json)

CONTROLS = ("regime", "state", "grain", "rainonly", "rainonly-regime", "rainonly-state")


def jobs(h: int):
    out = [(v, s) for v in N4_CORE for s in SEEDS]
    if h == 6:
        out += [(v, 0) for v in CONTROLS]
    return out


def model_path(variant, h, seed, fold=None):
    tag = "" if fold is None else f"__f{fold}"
    return MODELS / f"hgb_{variant}__H{h}__s{seed}{tag}.joblib"


def validate(horizons):
    rows = []
    for h in horizons:
        tr, va = design("train", h, "both"), design("val", h, "both")
        names = tr["feature_names"]
        for variant, seed in jobs(h):
            cols = variant_columns(names, variant)
            Xtr, Xva = tr["Xn"][:, cols], va["Xn"][:, cols]
            t0 = time.time()
            occ, it_occ = fit_hgb(Xtr, tr["y_occ"], Xva, va["y_occ"], "occ", seed)
            amt, it_amt = fit_hgb(Xtr, tr["y_total"], Xva, va["y_total"], "amt", seed)
            secs = time.time() - t0
            joblib.dump({"occ": occ, "amt": amt, "it_occ": it_occ, "it_amt": it_amt,
                         "cols": cols, "names": [names[i] for i in cols]},
                        model_path(variant, h, seed), compress=3)
            p = predict_hgb(occ, Xva, it_occ, "occ")
            mu = predict_hgb(amt, Xva, it_amt, "amt")
            save(va, p, mu, "hgb", variant, seed)
            rows.append({"variant": variant, "horizon": h, "seed": seed, "n_features": len(cols),
                         "trees_occ": it_occ, "trees_amt": it_amt, "train_seconds": secs,
                         "val_brier_pooled": float(np.mean((p - va["y_occ"]) ** 2)),
                         "val_rmse_pooled": float(np.sqrt(np.mean((np.maximum(mu, 0) - va["y_total"]) ** 2)))})
            log(f"H={h} {variant:16s} s{seed}  trees {it_occ}/{it_amt}  "
                f"Brier {rows[-1]['val_brier_pooled']:.4f}  RMSE {rows[-1]['val_rmse_pooled']:.3f}  {secs:.0f}s")
        pd.DataFrame(rows).to_csv(RESULTS / f"hgb_training_H{h}.csv", index=False)
        rows = []
    # one record of the fixed configuration, for the freeze
    write_json(RESULTS / "hgb_selected.json", {
        "config": HGB, "note": "fixed for every feature set; trees by early stopping on val"})


def test(horizons):
    require_frozen("test_common")
    for h in horizons:
        te = design("test_common", h, "both")
        for variant, seed in jobs(h):
            m = joblib.load(model_path(variant, h, seed))
            assert m["names"] == [te["feature_names"][i] for i in m["cols"]]
            X = te["Xn"][:, m["cols"]]
            save(te, predict_hgb(m["occ"], X, m["it_occ"], "occ"),
                 predict_hgb(m["amt"], X, m["it_amt"], "amt"), "hgb", variant, seed)
        log(f"H={h}: test_common predictions written")


def spatial(h: int = 6, seed: int = 0):
    """RQ4. Per fold: train on train origins × the fold's training counties, early-stop on
    val origins × the same counties, predict test_common × the held-out counties. Held-out
    labels are never used; held-out inputs (their own history, and their cells in the
    statewide EOFs) are, as the shared protocol allows."""
    require_frozen("spatial")
    from common import S
    for variant in N4_CORE:
        frames = []
        for k in range(5):
            f = data.fold(k)
            tr = design("train", h, variant, counties=f["train"], fold=k)
            va = design("val", h, variant, counties=f["train"], fold=k)
            te = design("test_common", h, variant, counties=f["test"], fold=k)
            occ, it_occ = fit_hgb(tr["Xn"], tr["y_occ"], va["Xn"], va["y_occ"], "occ", seed)
            amt, it_amt = fit_hgb(tr["Xn"], tr["y_total"], va["Xn"], va["y_total"], "amt", seed)
            frames.append(S.to_frame(te, np.clip(predict_hgb(occ, te["Xn"], it_occ, "occ"), 0, 1),
                                     np.maximum(predict_hgb(amt, te["Xn"], it_amt, "amt"), 0)))
            log(f"spatial {variant} fold {k}: trees {it_occ}/{it_amt}")
        frame = pd.concat(frames, ignore_index=True)
        S.validate(frame, h, "spatial")
        path = S.pred_path("hgb", variant, h, "spatial", seed)
        frame.to_parquet(path, index=False, compression="zstd")


if __name__ == "__main__":
    hs = [int(a) for a in sys.argv[1:] if a.isdigit()] or list(data.HORIZONS)
    if "--spatial" in sys.argv:
        spatial()
    elif "--test" in sys.argv:
        test(hs)
    else:
        validate(hs)
