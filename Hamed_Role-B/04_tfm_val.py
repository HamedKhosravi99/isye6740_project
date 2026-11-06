"""Stage 3 — a tabular foundation model in context: TabICL, own vs + nearest (validation, H = 6).

    python Hamed_Role-B/04_tfm_val.py

TabICL replaces TabPFN here: on this laptop it is 3–5× cheaper at the same context size, and
its regressor returns the predictive mean (what RMSE rewards).

1. Settings check on the own variant (10 k validation rows): context size C ∈ {1000, 4000} ×
   ensemble size {1, 4}. Rule, fixed in advance: among settings that would score the 231 k
   test_common rows in ≤ 20 min per run, the cheapest whose Brier is within 0.5 % of the best
   of them. The same setting is then used for both variants (equal budget).
2. own and + nearest, 3 context draws (seeds) — the same context rows for both variants —
   classifier for p_occ and regressor for mu_total, on validation at stride 6 (4 origins a day,
   rotating). Partial validation files: score / compare with allow_partial=True.

Run in its own process — never next to LightGBM (OpenMP deadlock on macOS).
"""
from __future__ import annotations

import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np   # noqa: E402
import pandas as pd  # noqa: E402
import torch         # noqa: E402

from common import RESULTS, SEEDS, Timer, brier, features, log, rmse, save, write_json  # noqa: E402
from src.score import compare, score   # noqa: E402

torch.set_num_threads(int(os.environ.get("B_TORCH_THREADS", "1")))
H, STRIDE = 6, 6
VARIANTS = ("own", "nearest")
GRID = [(c, e) for c in (1000, 4000) for e in (1, 4)]
BUDGET_S = 20 * 60            # per test_common run (231 504 rows)


def tabicl(task: str, n_estimators: int, seed: int):
    from tabicl import TabICLClassifier, TabICLRegressor
    cls = TabICLClassifier if task == "occ" else TabICLRegressor
    return cls(n_estimators=n_estimators, device="cpu", random_state=seed)


def run(task, Xc, yc, Xq, n_estimators, seed, batch=4096):
    m = tabicl(task, n_estimators, seed)
    m.fit(Xc, yc)
    out = []
    for s in range(0, len(Xq), batch):
        x = Xq[s: s + batch]
        if task == "occ":
            proba = m.predict_proba(x)
            out.append(proba[:, list(m.classes_).index(True)] if True in m.classes_
                       else np.zeros(len(x)))
        else:
            out.append(m.predict(x))
    return np.concatenate(out)


def context_rows(n_rows: int, size: int, seed: int) -> np.ndarray:
    return np.sort(np.random.default_rng(seed).choice(n_rows, size, replace=False))


def settings_check(tr, va):
    q = np.random.default_rng(99).choice(len(va["Xn"]), 10_000, replace=False)
    rows = []
    for C, e in GRID:
        ctx = context_rows(len(tr["Xn"]), C, 0)
        t0 = time.time()
        p = run("occ", tr["Xn"][ctx], tr["y_occ"][ctx], va["Xn"][q], e, 0)
        sec = time.time() - t0
        rows.append({"context": C, "n_estimators": e, "brier": brier(p, va["y_occ"][q]),
                     "seconds_per_1000_rows": 1000 * sec / len(q)})
        log(f"settings C={C:5d} e={e}: brier {rows[-1]['brier']:.5f} "
            f"({rows[-1]['seconds_per_1000_rows']:.1f} s / 1000 rows)")
    df = pd.DataFrame(rows)
    df["feasible"] = df["seconds_per_1000_rows"] * 231.5 <= BUDGET_S
    feas = df[df["feasible"]] if df["feasible"].any() else df.nsmallest(1, "seconds_per_1000_rows")
    ok = feas[feas["brier"] <= feas["brier"].min() * 1.005]
    best = ok.sort_values("seconds_per_1000_rows").iloc[0]
    df.to_csv(RESULTS / "tabicl_settings.csv", index=False)
    chosen = {"context": int(best["context"]), "n_estimators": int(best["n_estimators"])}
    write_json(RESULTS / "tabicl_selected.json", chosen)
    log(f"chosen {chosen}")
    return chosen


def main():
    tr = {v: features("train", H, v) for v in VARIANTS}
    va = {v: features("val", H, v, stride=STRIDE) for v in VARIANTS}
    chosen = settings_check(tr["own"], va["own"])
    files = {v: [] for v in VARIANTS}
    for seed in SEEDS:
        ctx = context_rows(len(tr["own"]["Xn"]), chosen["context"], seed)    # shared rows
        for v in VARIANTS:
            t = Timer()
            Xc, Xq = tr[v]["Xn"][ctx], va[v]["Xn"]
            p = run("occ", Xc, tr[v]["y_occ"][ctx], Xq, chosen["n_estimators"], seed)
            mu = run("amount", Xc, tr[v]["y_total"][ctx], Xq, chosen["n_estimators"], seed)
            files[v].append(save(va[v], p, mu, "tabicl", v, seed, allow_partial=True))
            log(f"{files[v][-1].name}: brier {brier(p, va[v]['y_occ']):.5f} "
                f"rmse {rmse(mu, va[v]['y_total']):.4f} ({t})")
    s = {v: score(files[v], allow_partial=True).summary for v in VARIANTS}
    pd.DataFrame({v: s[v]["value"] for v in VARIANTS}).to_csv(RESULTS / "tabicl_val_scores.csv")
    c = compare(files["nearest"], files["own"], allow_partial=True).drop(columns="use")
    c.to_csv(RESULTS / "tabicl_val_compare.csv")
    log("nearest − own (val, stride 6):\n" + c.to_string(float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    main()
