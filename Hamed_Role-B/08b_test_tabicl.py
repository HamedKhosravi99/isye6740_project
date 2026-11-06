"""Stage 6b — the single test run, TabICL part: own vs + nearest on test_common; N2 T0 / T1.

    python Hamed_Role-B/08b_test_tabicl.py [--refreeze "reason"]    # own process (torch)

Same frozen settings, the same context rows (seeded) as on validation. Existing prediction
files are kept, so a crash resumes.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np   # noqa: E402
import torch         # noqa: E402

from common import RESULTS, SEEDS, Timer, features, freeze, log, read_json, save   # noqa: E402
from src import data   # noqa: E402
from src.score import PRED_DIR   # noqa: E402

torch.set_num_threads(int(os.environ.get("B_TORCH_THREADS", "1")))
T3 = __import__("04_tfm_val")
T4 = __import__("07_cold_tabicl")


def stage3(seeds=SEEDS):
    chosen = read_json(RESULTS / "tabicl_selected.json")
    tr = {v: features("train", 6, v) for v in T3.VARIANTS}
    te = {v: features("test_common", 6, v) for v in T3.VARIANTS}
    for seed in seeds:
        ctx = T3.context_rows(len(tr["own"]["Xn"]), chosen["context"], seed)   # as on val
        for v in T3.VARIANTS:
            if (PRED_DIR / f"tabicl_{v}__H6__test_common__s{seed}.parquet").exists():
                continue
            t = Timer()
            Xc = tr[v]["Xn"][ctx]
            p = T3.run("occ", Xc, tr[v]["y_occ"][ctx], te[v]["Xn"], chosen["n_estimators"], seed)
            mu = T3.run("amount", Xc, tr[v]["y_total"][ctx], te[v]["Xn"],
                        chosen["n_estimators"], seed)
            save(te[v], p, mu, "tabicl", v, seed)
            log(f"tabicl {v} s{seed} test_common ({t})")


def n2_fold(k: int):
    out = RESULTS / f"n2_tabicl_test_f{k}.parquet"
    if out.exists():
        return
    s = read_json(RESULTS / "n2_tabicl_selected.json")
    df = T4.run("test", [24, 72, 168], s["n_estimators"], [s["M"]], T4.TrainPool(), folds=[k])
    df.assign(origin=df["origin"].astype(int)).to_parquet(out, index=False)
    log(f"n2 tabicl fold {k} done")


def n2_assemble():
    if all((PRED_DIR / f"tabicl_{n}__H6__cold{K}.parquet").exists()
           for n in ("t0", "t1") for K in (24, 72, 168)):
        return
    import pandas as pd
    df = pd.concat([pd.read_parquet(RESULTS / f"n2_tabicl_test_f{k}.parquet") for k in range(5)])
    df.to_parquet(RESULTS / "n2_tabicl_test.parquet", index=False)
    for K in (24, 72, 168):
        d = data.load(f"cold{K}", 6)
        row = {o: i for i, o in enumerate(d["origin_idx"])}
        for method, name in (("T0", "t0"), ("T1", "t1")):
            g = df[(df["K"] == K) & (df["method"] == method)]
            P = np.full(d["y_total"].shape, np.nan)
            P[g["origin"].astype(int).map(row).to_numpy(), g["county"].to_numpy()] = g["p"].to_numpy()
            assert not np.isnan(P).any(), f"{method} K={K} incomplete"
            save(d, P, None, "tabicl", name, None, split=f"cold{K}")
    log("n2 tabicl cold files written")


def main():
    """--part stage3 [--seed S] | n2 --fold K | assemble (one HTCondor job each)."""
    reason = sys.argv[sys.argv.index("--refreeze") + 1] if "--refreeze" in sys.argv else None
    arg = lambda name: sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None  # noqa: E731
    part = arg("--part") or "all"
    freeze(reason)
    t = Timer()
    if part in ("all", "stage3"):
        stage3([int(arg("--seed"))] if arg("--seed") is not None else SEEDS)
    if part == "n2":
        n2_fold(int(arg("--fold")))
    if part == "all":
        for k in range(5):
            n2_fold(k)
    if part in ("all", "assemble"):
        n2_assemble()
    log(f"TabICL part {part} done ({t})")


if __name__ == "__main__":
    main()
