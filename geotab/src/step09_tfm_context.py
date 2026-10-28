"""Phases E + H - tabular foundation models under country-OOD, with context budgets
and context-selection strategies (retrieval baselines, SACR and its ablations)."""
from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd

from common import DOMAIN, META, RESULTS, ROOT, SEED, TARGET, save_csv
from modeling import DenseEncoder, all_metrics, macro_country, per_country
from tfm import CONTEXT_METHODS, TFMS, ctx_sacr, predict
from tfm_data import eval_subsample, load_all, make_views

_SACR_CFG = ROOT / "configs" / "sacr.json"
SACR_TUNED = (json.load(open(_SACR_CFG)) if _SACR_CFG.exists()
              else {"R": 5, "lam": 0.6})

warnings.filterwarnings("ignore")
PRED = RESULTS / "preds_tfm"
PRED.mkdir(parents=True, exist_ok=True)

SACR_ABLATIONS = {
    "SACR":                 dict(),
    "SACR-noDomain":        dict(use_domain=False),
    "SACR-noMissingness":   dict(use_missing=False),
    "SACR-noFeature":       dict(use_feature=False),
    "SACR-noDiversity":     dict(diversity=False),
    "SACR-noClassBalance":  dict(class_balance=False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="budget", choices=["budget", "retrieval", "ablation"])
    ap.add_argument("--models", default="TabPFN,TabICL")
    ap.add_argument("--budgets", default="2000,8000,32000")
    ap.add_argument("--fset", default="X_core")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--n-estimators", type=int, default=1)
    ap.add_argument("--R", type=int, default=SACR_TUNED["R"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--eval-cap", type=int, default=1200)
    args = ap.parse_args()

    models = args.models.split(",")
    budgets = [int(b) for b in args.budgets.split(",")]
    folds = [int(f) for f in args.folds.split(",")]
    out_name = args.out or f"tfm_{args.track}"

    df, cf, num, cat = load_all(args.fset)
    sub = eval_subsample(df, cf, cap=args.eval_cap)
    fold_of = dict(zip(cf[DOMAIN], cf["fold"]))
    N_FOLDS = int(cf["fold"].max()) + 1
    country = df[DOMAIN].values
    in_fold = np.array([fold_of.get(c, np.nan) for c in country], dtype=float)
    eligible = set(cf.loc[cf.eligible_eval, DOMAIN])
    is_elig = np.isin(country, list(eligible))

    D = pd.read_csv(RESULTS / "country_distance_combined.csv", index_col=0)

    rows = []
    for r in folds:
        te_m = np.zeros(len(df), bool)
        te_m[sub] = True
        te_m &= is_elig & (in_fold == r)
        va_m = is_elig & (in_fold == (r + 1) % N_FOLDS)
        tr_m = ~(is_elig & (in_fold == r)) & ~va_m

        enc = DenseEncoder(num, cat).fit(df[tr_m])
        src = make_views(df, num, cat, tr_m, enc)
        tgt_all = make_views(df, num, cat, te_m, enc)
        tgt_countries = sorted(set(tgt_all["country"]))
        src_countries = sorted(set(src["country"]))
        print(f"\n[fold {r}] src {len(src['y']):,} rows / {len(src_countries)} countries "
              f"| test {len(tgt_all['y']):,} rows / {len(tgt_countries)} countries",
              flush=True)

        rng = np.random.default_rng(SEED + r)

        # ---------------- track: equal context budget, random global -------------
        if args.track == "budget":
            for B in budgets:
                idx = CONTEXT_METHODS["RandomGlobal"](src, B, rng)
                Xc, yc = src["Z"][idx], src["y"][idx]
                for mname in models:
                    t0 = time.time()
                    try:
                        p = predict(mname, Xc, yc, tgt_all["Z"],
                                    n_estimators=args.n_estimators)
                    except Exception as e:
                        print(f"    {mname} B={B} FAILED: {type(e).__name__}: {e}",
                              flush=True)
                        rows.append({"fold": r, "model": mname, "budget": B,
                                     "context_method": "RandomGlobal",
                                     "status": f"FAILED:{type(e).__name__}"})
                        save_csv(pd.DataFrame(rows), RESULTS / f"{out_name}.csv")
                        continue
                    dt = time.time() - t0
                    pc = per_country(tgt_all["y"], p, tgt_all["country"])
                    rec = {"fold": r, "model": mname, "budget": B,
                           "context_method": "RandomGlobal", "status": "ok",
                           "seconds": round(dt, 1), "n_context": len(yc),
                           "n_test": len(p), **macro_country(pc),
                           **{f"pooled_{k}": v for k, v in
                              all_metrics(tgt_all["y"], p).items()}}
                    rows.append(rec)
                    pd.DataFrame({DOMAIN: tgt_all["country"], "y": tgt_all["y"],
                                  "p": p.astype("float32")}).to_parquet(
                        PRED / f"budget_f{r}__{mname}__B{B}.parquet", index=False)
                    print(f"    {mname:8s} B={B:6d}  macro-AUROC "
                          f"{rec.get('macro_auroc', float('nan')):.4f}  ({dt:.0f}s)",
                          flush=True)
                    save_csv(pd.DataFrame(rows), RESULTS / f"{out_name}.csv")

        # -------- tracks: retrieval baselines / SACR ablations (per country) -----
        else:
            if args.track == "retrieval":
                methods = {k: dict() for k in CONTEXT_METHODS}
                methods.update({k: v for k, v in SACR_ABLATIONS.items() if k != "SACR"})
            else:
                methods = SACR_ABLATIONS
            B = budgets[0]
            for t in tgt_countries:
                tm = tgt_all["country"] == t
                tgt = {k: (v[tm] if isinstance(v, np.ndarray) and len(v) == len(tm)
                           else v) for k, v in tgt_all.items()}
                rank = [c for c in D.loc[t, src_countries].sort_values().index]
                for meth, kw in methods.items():
                    fn = ctx_sacr if meth.startswith("SACR") else CONTEXT_METHODS[meth]
                    t0 = time.time()
                    idx = fn(src, B, rng, tgt=tgt, country_rank=np.array(rank),
                             R=args.R, lam=SACR_TUNED["lam"], **kw)
                    Xc, yc = src["Z"][idx], src["y"][idx]
                    if len(np.unique(yc)) < 2:
                        continue
                    for mname in models:
                        try:
                            p = predict(mname, Xc, yc, tgt["Z"],
                                        n_estimators=args.n_estimators)
                        except Exception as e:
                            print(f"    {t} {meth} {mname} FAILED {type(e).__name__}",
                                  flush=True)
                            continue
                        m = all_metrics(tgt["y"], p)
                        rows.append({"fold": r, DOMAIN: t, "model": mname,
                                     "budget": B, "context_method": meth,
                                     "status": "ok", "n_context": len(yc),
                                     "seconds": round(time.time() - t0, 1), **m})
                        pd.DataFrame({"y": tgt["y"], "p": p.astype("float32")}
                                     ).to_parquet(
                            PRED / f"{args.track}_f{r}__{t}__{mname}__{meth}.parquet",
                            index=False)
                save_csv(pd.DataFrame(rows), RESULTS / f"{out_name}.csv")
                done = pd.DataFrame(rows)
                d_ = done[done[DOMAIN] == t] if DOMAIN in done else done
                print(f"    {t}: " + "  ".join(
                    f"{m_}={v_:.3f}" for m_, v_ in
                    zip(d_["context_method"], d_["auroc"])), flush=True)

    res = pd.DataFrame(rows)
    save_csv(res, RESULTS / f"{out_name}.csv")
    print("\n=== SUMMARY ===")
    if args.track == "budget":
        print(res.groupby(["model", "budget"])["macro_auroc"].mean().to_string())
    else:
        print(res.groupby(["model", "context_method"])
              [["auroc", "auprc", "brier", "ece"]].mean().to_string())


if __name__ == "__main__":
    main()
