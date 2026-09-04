"""Compute-efficiency table (plan 5.10 / 4.26): time, memory and data footprint."""
from __future__ import annotations

import argparse
import platform
import resource
import time
import warnings

import numpy as np
import pandas as pd
import psutil

from common import DOMAIN, META, PROC, RESULTS, SEED, TARGET, save_csv, save_json
from features import build_features
from modeling import DenseEncoder, get_set
from tfm_data import eval_subsample, make_views

warnings.filterwarnings("ignore")


def peak_rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if r > 1e9 else r / 1e6      # macOS reports bytes, Linux KB


def _merge():
    parts = sorted(RESULTS.glob("compute_efficiency_*.csv"))
    if parts:
        pd.concat([pd.read_csv(f) for f in parts], ignore_index=True).to_csv(
            RESULTS / "compute_efficiency.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="classical", choices=["classical", "tfm"])
    args = ap.parse_args()

    df = build_features(pd.read_parquet(PROC / "census_primary.parquet"))
    y = df[TARGET].values.astype(int)
    cf = pd.read_csv(META / "country_folds.csv")
    num, cat = get_set("X_core")
    sub = eval_subsample(df, cf, cap=400)
    fold_of = dict(zip(cf[DOMAIN], cf["fold"]))
    country = df[DOMAIN].values
    in_fold = np.array([fold_of.get(c, np.nan) for c in country], dtype=float)
    eligible = set(cf.loc[cf.eligible_eval, DOMAIN])
    is_elig = np.isin(country, list(eligible))

    r = 0
    te_full = is_elig & (in_fold == r)
    te_m = np.zeros(len(df), bool); te_m[sub] = True; te_m &= te_full
    va_m = is_elig & (in_fold == 1)
    tr_m = ~te_full & ~va_m

    out_csv = RESULTS / f"compute_efficiency_{args.part}.csv"
    rows = []
    proc = psutil.Process()

    # LightGBM/CatBoost and torch both bring their own OpenMP runtime; mixing them
    # in one process segfaults on this host, so the two halves run separately.
    for mname in (["LogisticRegression", "LightGBM", "CatBoost", "FT-Transformer"]
                  if args.part == "classical" else []):
        from runners import RUNNERS
        m0 = proc.memory_info().rss / 1e9
        t0 = time.time()
        p = RUNNERS[mname](df[tr_m], df[va_m], df[te_m], y[tr_m], y[va_m], num, cat)
        dt = time.time() - t0
        rows.append({"model": mname, "kind": "trained",
                     "train_rows": int(tr_m.sum()), "context_rows": np.nan,
                     "n_features": len(num) + len(cat),
                     "fit_plus_predict_seconds": round(dt, 1),
                     "test_rows": int(te_m.sum()),
                     "peak_rss_gb": round(max(m0, proc.memory_info().rss / 1e9), 2),
                     "device": "cpu" if mname != "FT-Transformer" else "mps"})
        print(f"  {mname:20s} {dt:7.1f}s", flush=True)
        save_csv(pd.DataFrame(rows), out_csv)

    if args.part == "classical":
        res = pd.DataFrame(rows)
        save_csv(res, out_csv)
        _merge()
        print(res.to_string(index=False))
        return

    from tfm import PREFERRED_DEVICE, ctx_random_global, predict
    enc = DenseEncoder(num, cat).fit(df[tr_m])
    src = make_views(df, num, cat, tr_m, enc)
    tgt = make_views(df, num, cat, te_m, enc)
    rng = np.random.default_rng(SEED)
    for mname in ["TabPFN", "TabICL", "TabDPT"]:
        for B in [2000, 8000, 32000]:
            idx = ctx_random_global(src, B, rng)
            m0 = proc.memory_info().rss / 1e9
            t0 = time.time()
            try:
                kw = {"context_size": min(B, 2048)} if mname == "TabDPT" else {}
                if mname == "TabDPT":
                    _ = predict(mname, src["Z"][idx], src["y"][idx], tgt["Z"], **kw)
                else:
                    _ = predict(mname, src["Z"][idx], src["y"][idx], tgt["Z"],
                                n_estimators=1)
                dt = time.time() - t0
                status = "ok"
            except Exception as e:
                dt = time.time() - t0
                status = f"FAILED:{type(e).__name__}"
            rows.append({"model": mname, "kind": "in-context",
                         "train_rows": 0, "context_rows": B,
                         "n_features": src["Z"].shape[1],
                         "fit_plus_predict_seconds": round(dt, 1),
                         "test_rows": int(te_m.sum()),
                         "peak_rss_gb": round(max(m0, proc.memory_info().rss / 1e9), 2),
                         "device": PREFERRED_DEVICE.get(mname, "cpu"),
                         "status": status})
            print(f"  {mname:20s} B={B:6d} {dt:7.1f}s  {status}", flush=True)
            save_csv(pd.DataFrame(rows), out_csv)

    res = pd.DataFrame(rows)
    save_csv(res, out_csv)
    _merge()
    save_json({"platform": platform.platform(), "machine": platform.machine(),
               "python": platform.python_version(),
               "cpu_count": psutil.cpu_count(),
               "total_ram_gb": round(psutil.virtual_memory().total / 1e9, 1)},
              RESULTS / "hardware.json")
    print("\n=== COMPUTE EFFICIENCY ===")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
