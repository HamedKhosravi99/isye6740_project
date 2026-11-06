"""Stage 4b — N2 cold start with TabICL in context (occurrence, H = 6): tune on validation.

    python Hamed_Role-B/07_cold_tabicl.py             # own process (torch); after 05_rq4_folds.py

  T0  context = the new county's K labelled hours only. Descriptive: at K = 24 most histories
      hold a single class. One-class rule, fixed in advance: p = (positives + α·π) / (K_rows + α)
      with π the training counties' base rate and α = 10; the share of fallbacks is reported.
  T1  context = the K hours + M rows drawn at random from the 2020–21 train rows of the 5
      nearest training counties, excluding origins within ±30 days of the episode (so
      validation episodes do not get the recency that test episodes cannot have).
M is tuned at K = 72 on the validation episodes, then frozen. Same information as G1.

Writes results/n2_tabicl_val.parquet, n2_tabicl_val.csv, n2_tabicl_selected.json.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np   # noqa: E402
import pandas as pd  # noqa: E402
import torch         # noqa: E402

from common import RESULTS, Timer, log, read_json, write_json   # noqa: E402
from src import data, spatial   # noqa: E402

torch.set_num_threads(int(os.environ.get("B_TORCH_THREADS", "1")))
H, K_TUNE, VARIANT = 6, 72, "nearest"
M_GRID = (300, 1000)
ALPHA, EXCLUDE_DAYS, N_NEIGHBOURS = 10.0, 30, 5


def tabicl(n_estimators: int):
    from tabicl import TabICLClassifier
    return TabICLClassifier(n_estimators=n_estimators, device="cpu", random_state=0)


def predict(Xc, yc, Xe, n_estimators, prior):
    """TabICL in context; one-class contexts use the shrunken-rate rule."""
    if yc.min() == yc.max():
        return np.full(len(Xe), (yc.sum() + ALPHA * prior) / (len(yc) + ALPHA)), True
    m = tabicl(n_estimators)
    m.fit(Xc, yc)
    proba = m.predict_proba(Xe)
    return proba[:, list(m.classes_).index(True)], False


class TrainPool:
    """Train-split rows of all counties (built once), to draw T1's context from."""

    def __init__(self):
        t = data.tabular("train", H, nbr=VARIANT)
        self.X = t["X"].to_numpy(np.float32)
        self.y = t["y_occ"]
        self.origins = data.origins("train")
        self.n_cty = len(data.raw()["county_id"])

    def draw(self, counties, e0: int, m: int, rng) -> np.ndarray:
        ok = np.flatnonzero(np.abs(self.origins - e0) > EXCLUDE_DAYS * 24)
        rows = (ok[:, None] * self.n_cty + np.asarray(counties)[None, :]).ravel()
        return np.sort(rng.choice(rows, min(m, len(rows)), replace=False))


def nearest_training(c: int, train_counties) -> np.ndarray:
    d = spatial.distance_km()[c, train_counties].copy()
    cells = spatial.cell_of()[train_counties]
    order, seen, out = np.argsort(d, kind="stable"), set(), []
    for j in order:                                   # distinct cells, nearest first
        if cells[j] not in seen:
            seen.add(cells[j])
            out.append(train_counties[j])
        if len(out) == N_NEIGHBOURS:
            break
    return np.array(out)


def run(split: str, Ks, n_estimators: int, Ms, pool: TrainPool, folds=range(5)) -> pd.DataFrame:
    rows = []
    for k in folds:
        f = data.fold(k)
        prior = float(pool.y.reshape(-1, pool.n_cty)[:, f["train"]].mean())
        for K in Ks:
            t = Timer()
            for e, ep in enumerate(data.cold_start(K, H, split=split)["episodes"]):
                for c in f["test"]:
                    h = data.tabular(split, H, nbr=VARIANT, origin_idx=ep["history"], counties=[c])
                    v = data.tabular(split, H, nbr=VARIANT, origin_idx=ep["eval"], counties=[c])
                    Xh, yh, Xe = h["X"].to_numpy(np.float32), h["y_occ"], v["X"].to_numpy(np.float32)
                    base = {"fold": k, "K": K, "episode": e, "county": int(c),
                            "origin": ep["eval"], "y": v["y_occ"], "hist_pos": int(yh.sum())}
                    p, fb = predict(Xh, yh, Xe, n_estimators, prior)
                    rows.append({**base, "method": "T0", "setting": "-", "p": p, "fallback": fb})
                    rng = np.random.default_rng([k, K, e, int(c)])     # one stream per context
                    nb = nearest_training(int(c), f["train"])
                    for M in Ms:
                        r = pool.draw(nb, ep["e0"], M, rng)
                        Xc = np.concatenate([Xh, pool.X[r]])
                        yc = np.concatenate([yh, pool.y[r]])
                        p, fb = predict(Xc, yc, Xe, n_estimators, prior)
                        rows.append({**base, "method": "T1", "setting": str(M), "p": p,
                                     "fallback": fb})
            log(f"{split} fold {k} K={K} done ({t})")
    out = pd.DataFrame(rows).explode(["origin", "y", "p"], ignore_index=True)
    out["p"] = out["p"].astype(float)
    out["y"] = out["y"].astype(bool)
    return out


def county_brier(df: pd.DataFrame) -> float:
    return float(((df["p"] - df["y"]) ** 2).groupby(df["county"]).mean().mean())


def main():
    n_est = read_json(RESULTS / "tabicl_selected.json")["n_estimators"]
    pool = TrainPool()
    t = Timer()
    df = run("val", [K_TUNE], n_est, M_GRID, pool)
    df.drop(columns=["origin"]).to_parquet(RESULTS / "n2_tabicl_val.parquet", index=False)
    summary = (df.groupby(["method", "setting"]).apply(county_brier, include_groups=False)
               .rename("brier").reset_index())
    fb = df.groupby(["method", "setting"])["fallback"].mean().rename("share_fallback")
    summary = summary.merge(fb, on=["method", "setting"])
    summary.to_csv(RESULTS / "n2_tabicl_val.csv", index=False)
    best_m = int(summary[summary["method"] == "T1"].sort_values("brier").iloc[0]["setting"])
    write_json(RESULTS / "n2_tabicl_selected.json", {"variant": VARIANT, "K_tuned": K_TUNE,
                                                    "M": best_m, "n_estimators": n_est})
    log("validation, K = 72:\n" + summary.to_string(index=False, float_format=lambda x: f"{x:.5f}")
        + f"\nselected M = {best_m} ({t})")


if __name__ == "__main__":
    main()
