"""Second tuning stage + the validation-selected SACR configuration.

Stage 1 (step09c) tuned the domain breadth R and the similarity weight lambda.
Those two were the only knobs tuned, which left the diversity and class-balance
switches at their defaults while the baselines had no comparable freedom.  This
stage grids the two switches on validation-fold countries as well, freezes the
winner, and then evaluates that single configuration on the test countries as
`SACR-tuned`.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
import warnings

import numpy as np
import pandas as pd

from common import DOMAIN, META, RESULTS, ROOT, SEED, save_csv, save_json
from modeling import DenseEncoder, all_metrics, macro_country, per_country
from tfm import ctx_sacr, predict
from tfm_data import eval_subsample, load_all, make_views

warnings.filterwarnings("ignore")


def views_for(df, cf, num, cat, r, cap, target_fold):
    fold_of = dict(zip(cf[DOMAIN], cf["fold"]))
    N = int(cf["fold"].max()) + 1
    country = df[DOMAIN].values
    in_fold = np.array([fold_of.get(c, np.nan) for c in country], dtype=float)
    eligible = set(cf.loc[cf.eligible_eval, DOMAIN])
    is_elig = np.isin(country, list(eligible))
    sub = eval_subsample(df, cf, cap=cap)
    te_m = np.zeros(len(df), bool); te_m[sub] = True
    te_m &= is_elig & (in_fold == target_fold)
    tr_m = ~(is_elig & (in_fold == target_fold)) & ~(is_elig & (in_fold == (r + 1) % N))
    if target_fold != r:                       # tuning: test fold must stay unseen
        tr_m &= ~(is_elig & (in_fold == r))
    enc = DenseEncoder(num, cat).fit(df[tr_m])
    return make_views(df, num, cat, tr_m, enc), make_views(df, num, cat, te_m, enc)


def evaluate(src, tgt_all, D, model, budget, rng, **sacr_kw):
    src_countries = sorted(set(src["country"]))
    aucs, recs = [], []
    for t in sorted(set(tgt_all["country"])):
        tm = tgt_all["country"] == t
        tgt = {"Zobs": tgt_all["Zobs"][tm], "M": tgt_all["M"][tm]}
        rank = np.array([c for c in D.loc[t, src_countries].sort_values().index])
        idx = ctx_sacr(src, budget, rng, tgt=tgt, country_rank=rank, **sacr_kw)
        if len(np.unique(src["y"][idx])) < 2:
            continue
        try:
            p = predict(model, src["Z"][idx], src["y"][idx], tgt_all["Z"][tm],
                        n_estimators=1)
        except Exception:
            continue
        m = all_metrics(tgt_all["y"][tm], p)
        m[DOMAIN] = t
        recs.append(m)
        if np.isfinite(m["auroc"]):
            aucs.append(m["auroc"])
    return (float(np.mean(aucs)) if aucs else np.nan), pd.DataFrame(recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="TabPFN")
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--tune-folds", default="0,1")
    ap.add_argument("--eval-cap", type=int, default=300)
    args = ap.parse_args()

    df, cf, num, cat = load_all("X_core")
    D = pd.read_csv(RESULTS / "country_distance_combined.csv", index_col=0)
    base = json.load(open(ROOT / "configs" / "sacr.json"))
    N = int(cf["fold"].max()) + 1

    print(f"stage-1 selection: R={base['R']} lambda={base['lam']}")
    rows = []
    for r in [int(x) for x in args.tune_folds.split(",")]:
        src, tgt = views_for(df, cf, num, cat, r, 200, (r + 1) % N)
        rng = np.random.default_rng(SEED + r)
        for div, cb in itertools.product([True, False], [True, False]):
            t0 = time.time()
            auc, _ = evaluate(src, tgt, D, args.model, args.budget, rng,
                              R=base["R"], lam=base["lam"],
                              diversity=div, class_balance=cb)
            rows.append({"fold": r, "diversity": div, "class_balance": cb,
                         "macro_auroc": auc, "seconds": round(time.time() - t0, 1)})
            print(f"  div={div!s:5s} cb={cb!s:5s}  val macro-AUROC {auc:.4f} "
                  f"({rows[-1]['seconds']:.0f}s)", flush=True)
            save_csv(pd.DataFrame(rows), RESULTS / "sacr_tuning_stage2.csv")

    st = pd.DataFrame(rows).groupby(["diversity", "class_balance"])["macro_auroc"] \
        .mean().reset_index()
    best = st.loc[st["macro_auroc"].idxmax()]
    cfg = {**base, "diversity": bool(best["diversity"]),
           "class_balance": bool(best["class_balance"]),
           "stage2_selection": "mean macro-country AUROC over validation-fold countries"}
    save_json(cfg, ROOT / "configs" / "sacr.json")
    print("\n=== stage-2 grid (validation countries) ===")
    print(st.round(4).to_string(index=False))
    print(f"\nfrozen SACR configuration: R={cfg['R']} lambda={cfg['lam']} "
          f"diversity={cfg['diversity']} class_balance={cfg['class_balance']}")

    print("\n=== SACR-tuned on the test countries of every fold ===")
    out = []
    for r in range(N):
        src, tgt = views_for(df, cf, num, cat, r, args.eval_cap, r)
        rng = np.random.default_rng(SEED + 500 + r)
        auc, recs = evaluate(src, tgt, D, args.model, args.budget, rng,
                             R=cfg["R"], lam=cfg["lam"],
                             diversity=cfg["diversity"],
                             class_balance=cfg["class_balance"])
        recs["fold"] = r
        recs["model"] = args.model
        recs["context_method"] = "SACR-tuned"
        recs["budget"] = args.budget
        recs["status"] = "ok"
        out.append(recs)
        print(f"  fold {r}: macro-AUROC {auc:.4f} ({len(recs)} countries)", flush=True)
        save_csv(pd.concat(out, ignore_index=True),
                 RESULTS / "tfm_retrieval_sacrtuned.csv")
    res = pd.concat(out, ignore_index=True)
    save_csv(res, RESULTS / "tfm_retrieval_sacrtuned.csv")
    print(f"\nSACR-tuned overall macro-country AUROC: {res['auroc'].mean():.4f}")


if __name__ == "__main__":
    main()
