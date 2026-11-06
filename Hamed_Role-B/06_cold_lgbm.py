"""Stage 4a — N2 cold start with LightGBM (occurrence, H = 6): tune on validation episodes.

    python Hamed_Role-B/06_cold_lgbm.py               # after 05_rq4_folds.py

A county is new when its fold is held out. Methods (information set of SHARED_PACKAGE.md):
  G0   the fold's model (trained on its training counties), zero-shot — ignores the K hours
  G1   G0 plus a small correction booster fitted on the K labelled hours, starting from G0's
       raw scores (init_score); ≤ 4 leaves, ≥ 3 rows per leaf — a real update, not a no-op
  G1'  G0 with a shrunken intercept shift δ on its log-odds: argmin_δ log loss on the K hours
       + λδ²/2 — still informative when the K hours are all dry (≈ 60 % of K = 24 histories)
Settings are tuned at K = 72 on the 13 validation episodes and frozen for every K; the test
episodes run once, in Stage 6. Each (episode, county) is fitted on that county's own K hours
only (counties=[c]); no other county's 2022 labels are touched.

Writes results/n2_lgbm_val.csv, results/n2_lgbm_selected.json.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import HERE, RESULTS, Timer, log, write_json
from src import data

H, K_TUNE, VARIANT = 6, 72, "nearest"
G1_GRID = [{"rounds": r, "learning_rate": lr} for r in (5, 20) for lr in (0.05, 0.2)]
G1P_GRID = [1.0, 5.0, 25.0]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def g1(z_h, X_h, y_h, z_e, X_e, rounds, learning_rate):
    """Correction booster on top of G0's raw scores. Returns eval probabilities."""
    if y_h.min() == y_h.max():            # one class: LightGBM cannot fit a correction
        return sigmoid(z_e), False
    params = {"objective": "binary", "num_leaves": 4, "min_data_in_leaf": 3,
              "min_sum_hessian_in_leaf": 1e-3, "learning_rate": learning_rate,
              "lambda_l2": 1.0, "max_bin": 63, "min_data_in_bin": 1,
              "feature_pre_filter": False, "num_threads": 1, "verbose": -1, "seed": 0}
    d = lgb.Dataset(X_h, label=y_h.astype(float), init_score=z_h, params=params)
    b = lgb.train(params, d, num_boost_round=rounds)
    return sigmoid(z_e + b.predict(X_e, raw_score=True)), b.num_trees() > 0


def g1_prime(z_h, y_h, z_e, lam):
    """Shrunken intercept shift on G0's log-odds (Newton, 25 steps)."""
    d = 0.0
    y = y_h.astype(float)
    for _ in range(25):
        s = sigmoid(z_h + d)
        d -= ((s - y).sum() + lam * d) / ((s * (1 - s)).sum() + lam)
    return sigmoid(z_e + d)


def run(split: str, Ks, settings=None) -> pd.DataFrame:
    """Predictions for every fold × K × episode × held-out county. settings=None → the
    tuning grids; else the frozen settings."""
    rows = []
    for k in range(5):
        g0 = lgb.Booster(model_file=str(HERE / "models" / f"rq4_{VARIANT}_f{k}_occ.txt"))
        for K in Ks:
            for e, ep in enumerate(data.cold_start(K, H, split=split)["episodes"]):
                for c in data.fold(k)["test"]:
                    h = data.tabular(split, H, nbr=VARIANT, origin_idx=ep["history"], counties=[c])
                    v = data.tabular(split, H, nbr=VARIANT, origin_idx=ep["eval"], counties=[c])
                    Xh, Xe = h["X"].to_numpy(np.float32), v["X"].to_numpy(np.float32)
                    yh = h["y_occ"]
                    zh, ze = g0.predict(Xh, raw_score=True), g0.predict(Xe, raw_score=True)
                    base = {"fold": k, "K": K, "episode": e, "county": int(c),
                            "origin": ep["eval"], "y": v["y_occ"], "hist_pos": int(yh.sum())}
                    rows.append({**base, "method": "G0", "setting": "-", "p": sigmoid(ze)})
                    for g in (G1_GRID if settings is None else [settings["G1"]]):
                        p, moved = g1(zh, Xh, yh, ze, Xe, **g)
                        rows.append({**base, "method": "G1", "setting": str(g), "p": p,
                                     "moved": moved})
                    for lam in (G1P_GRID if settings is None else [settings["G1'"]]):
                        rows.append({**base, "method": "G1'", "setting": str(lam),
                                     "p": g1_prime(zh, yh, ze, lam)})
            log(f"{split} fold {k} K={K} done")
    out = pd.DataFrame(rows).explode(["origin", "y", "p"], ignore_index=True)
    out[["p"]] = out[["p"]].astype(float)
    out["y"] = out["y"].astype(bool)
    return out


def county_brier(df: pd.DataFrame) -> float:
    return float(((df["p"] - df["y"]) ** 2).groupby(df["county"]).mean().mean())


def main():
    t = Timer()
    df = run("val", [K_TUNE])
    df.drop(columns=["origin"]).to_parquet(RESULTS / "n2_lgbm_val.parquet", index=False)
    summary = (df.groupby(["method", "setting"]).apply(county_brier, include_groups=False)
               .rename("brier").reset_index())
    moved = df[df["method"] == "G1"].groupby("setting")["moved"].mean().rename("share_moved")
    summary = summary.merge(moved, on="setting", how="left")
    summary.to_csv(RESULTS / "n2_lgbm_val.csv", index=False)
    pick = {m: summary[summary["method"] == m].sort_values("brier").iloc[0]["setting"]
            for m in ("G1", "G1'")}
    selected = {"variant": VARIANT, "K_tuned": K_TUNE, "G1": eval(pick["G1"]),
                "G1'": float(pick["G1'"])}
    write_json(RESULTS / "n2_lgbm_selected.json", selected)
    g0 = df[df["method"] == "G0"]["p"].to_numpy()
    for m in ("G1", "G1'"):
        sel = df[(df["method"] == m) & (df["setting"] == str(pick[m]))]["p"].to_numpy()
        log(f"{m}: mean |p − p_G0| = {np.abs(sel - g0).mean():.4f} (must be > 0)")
    log("validation, K = 72:\n" + summary.to_string(index=False, float_format=lambda x: f"{x:.5f}")
        + f"\nselected {selected} ({t})")


if __name__ == "__main__":
    main()
