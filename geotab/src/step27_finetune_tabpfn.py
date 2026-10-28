"""Does a country-meta-learned prior beat TabPFN's synthetic prior at few-shot?

The one place foundation models win on this benchmark is scarce target labels
(K=8: TabPFN 0.833 vs LightGBM 0.688).  TabPFN's prior comes from synthetic
data.  A model whose weights have been adapted on 150+ real countries should
have a better prior for the 151st -- if it does not, the "domain foundation
model" angle is closed.

Protocol
  * fine-tune on TRAINING-fold countries only; each episode is one country
    split into context / query, so the objective is literally "predict a
    municipality's label from other municipalities of the same country"
  * epoch selection on VALIDATION-fold countries only (few-shot AUROC)
  * evaluate on the held-out TEST fold with the step10 protocol, stock vs
    fine-tuned, paired over (country, K, rep)
"""
from __future__ import annotations

import argparse
import copy
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import DOMAIN, META, RESULTS, ROOT, SEED, TARGET, save_csv
from modeling import DenseEncoder, all_metrics
from tfm import ctx_random_global, pick_device
from tfm_data import eval_subsample, load_all, make_views

warnings.filterwarnings("ignore")
torch.manual_seed(SEED)

from tabpfn import TabPFNClassifier
from tabpfn.finetune_utils import clone_model_for_evaluation
from tabpfn.utils import meta_dataset_collator

KS = [8, 32, 128]
N_REPS = {8: 5, 32: 5, 128: 3}
CTX_BUDGET = 2000


# ------------------------------------------------------------ episodes ------
def make_split_fn(rng, lo=16, hi=1000):
    """Context size drawn log-uniformly in [lo, hi] so episodes span the few-shot
    regime the model is later evaluated in."""
    def split(x, y):
        n = len(y)
        n_ctx = int(np.clip(np.exp(rng.uniform(np.log(lo), np.log(hi))), lo, n - 50))
        idx = rng.permutation(n)
        pos = idx[y[idx] == 1]; neg = idx[y[idx] == 0]
        k_pos = int(np.clip(round(n_ctx * y.mean()), 1, len(pos) - 1))
        k_neg = int(np.clip(n_ctx - k_pos, 1, len(neg) - 1))
        ctx = np.concatenate([pos[:k_pos], neg[:k_neg]])
        qry = np.setdiff1d(idx, ctx)
        return x[ctx], x[qry], y[ctx], y[qry]
    return split


def country_episodes(src, countries, cap, rng, min_rows=300):
    Xs, ys, used = [], [], []
    for c in countries:
        m = src["country"] == c
        if m.sum() < min_rows or len(np.unique(src["y"][m])) < 2:
            continue
        idx = np.where(m)[0]
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        Xs.append(src["Z"][idx].astype(np.float32)); ys.append(src["y"][idx]); used.append(c)
    return Xs, ys, used


# ---------------------------------------------------------- few-shot eval ---
def fewshot_eval(model_factory, src, tgt_all, countries, ks, reps, rng_seed, tag,
                 regimes=("TargetOnlyK", "Source+K")):
    rows = []
    for t in countries:
        tm = tgt_all["country"] == t
        Zt, yt = tgt_all["Z"][tm], tgt_all["y"][tm]
        n_t = len(yt)
        for K in ks:
            if K >= n_t - 50:
                continue
            for rep in range(reps[K]):
                rng = np.random.default_rng(rng_seed + 31 * rep + K)
                pos, neg = np.where(yt == 1)[0], np.where(yt == 0)[0]
                if len(pos) < 2 or len(neg) < 2:
                    continue
                k_pos = max(1, min(len(pos) - 1, int(round(K * yt.mean()))))
                k_neg = min(len(neg) - 1, K - k_pos)
                if k_neg < 1:
                    continue
                sup = np.concatenate([rng.choice(pos, k_pos, replace=False),
                                      rng.choice(neg, k_neg, replace=False)])
                q = np.setdiff1d(np.arange(n_t), sup)
                if len(np.unique(yt[q])) < 2:
                    continue
                Zs, ys = Zt[sup], yt[sup]
                for regime in regimes:
                    if regime == "TargetOnlyK":
                        Xc, yc = Zs, ys
                    else:
                        base = ctx_random_global(src, CTX_BUDGET, np.random.default_rng(rng_seed))
                        Xc = np.vstack([src["Z"][base], Zs]); yc = np.concatenate([src["y"][base], ys])
                    try:
                        m = model_factory()
                        m.fit(Xc, yc)
                        p = m.predict_proba(Zt[q])[:, 1]
                    except Exception as e:
                        print(f"      {tag} {t} K={K} {regime} failed: {type(e).__name__}", flush=True)
                        continue
                    met = all_metrics(yt[q], p)
                    met.update(model=tag, regime=regime, K=K, rep=rep, **{DOMAIN: t})
                    rows.append(met)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--episode-cap", type=int, default=3000)
    ap.add_argument("--max-source-countries", type=int, default=80)
    ap.add_argument("--n-countries", type=int, default=15)
    ap.add_argument("--eval-cap", type=int, default=400)
    ap.add_argument("--n-val-countries", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="finetune_tabpfn")
    args = ap.parse_args()
    folds = [int(f) for f in args.folds.split(",")]
    if args.smoke:
        args.epochs, args.max_source_countries, args.n_countries = 1, 4, 2
        args.episode_cap, args.n_val_countries = 800, 2
        N_REPS.update({8: 1, 32: 1, 128: 1})

    device = pick_device()
    print(f"device: {device}", flush=True)

    df, cf, num, cat = load_all("X_core")
    sub = eval_subsample(df, cf, cap=args.eval_cap)
    fold_of = dict(zip(cf[DOMAIN], cf["fold"]))
    N_FOLDS = int(cf["fold"].max()) + 1
    country = df[DOMAIN].values
    in_fold = np.array([fold_of.get(c, np.nan) for c in country], dtype=float)
    eligible = set(cf.loc[cf.eligible_eval, DOMAIN])
    is_elig = np.isin(country, list(eligible))

    # the same 15-country few-shot subset step10 used
    sev = pd.read_csv(RESULTS / "country_shift_severity.csv").sort_values("d_combined_wmean")
    take = np.linspace(0, len(sev) - 1, args.n_countries).round().astype(int)
    fewshot_countries = set(sev.iloc[take][DOMAIN])

    def factory_stock():
        return TabPFNClassifier(device=device, n_estimators=1, random_state=SEED,
                                ignore_pretraining_limits=True)

    all_rows, train_log = [], []
    for r in folds:
        val_f = (r + 1) % N_FOLDS
        te_m = np.zeros(len(df), bool); te_m[sub] = True
        te_m &= is_elig & (in_fold == r)
        va_m = np.zeros(len(df), bool); va_m[sub] = True
        va_m &= is_elig & (in_fold == val_f)
        tr_m = ~(is_elig & (in_fold == r)) & ~(is_elig & (in_fold == val_f))
        enc = DenseEncoder(num, cat).fit(df[tr_m])
        src = make_views(df, num, cat, tr_m, enc)
        tgt = make_views(df, num, cat, te_m, enc)
        val = make_views(df, num, cat, va_m, enc)
        rng = np.random.default_rng(SEED + r)

        # ---- episodes from the largest source countries ----------------------
        src_counts = pd.Series(src["country"]).value_counts()
        src_countries = list(src_counts.index[: args.max_source_countries])
        Xs, ys, used = country_episodes(src, src_countries, args.episode_cap, rng)
        val_countries = sorted(set(val["country"]))[: args.n_val_countries]
        test_countries = sorted(set(tgt["country"]) & fewshot_countries)
        print(f"\n[fold {r}] {len(used)} source-country episodes (<= {args.episode_cap} rows) "
              f"| {len(val_countries)} val countries | {len(test_countries)} test countries",
              flush=True)

        # ---- fine-tune ---------------------------------------------------------
        clf = TabPFNClassifier(device=device, n_estimators=1, random_state=SEED,
                               ignore_pretraining_limits=True, fit_mode="batched",
                               differentiable_input=False,
                               inference_precision=torch.float32)
        datasets = clf.get_preprocessed_datasets(Xs, ys, make_split_fn(rng),
                                                 max_data_size=args.episode_cap)
        loader = DataLoader(datasets, batch_size=1, collate_fn=meta_dataset_collator,
                            shuffle=True)
        opt = torch.optim.Adam(clf.model_.parameters(), lr=args.lr)
        eval_args = dict(device=device, n_estimators=1, random_state=SEED,
                         ignore_pretraining_limits=True)

        def val_score(model):
            f = lambda: clone_model_for_evaluation(model, eval_args, TabPFNClassifier)
            d = fewshot_eval(f, src, val, val_countries, [8, 32], {8: 2, 32: 2},
                             SEED + 900 + r, "val")
            return float(d["auroc"].mean()) if len(d) else float("nan")

        best_state, best_val, best_ep = None, -np.inf, -1
        v0 = val_score(clf)
        train_log.append({"fold": r, "epoch": 0, "train_loss": np.nan, "val_fewshot_auroc": v0})
        print(f"    epoch 0 (stock)   val few-shot AUROC {v0:.4f}", flush=True)
        best_state, best_val, best_ep = copy.deepcopy(clf.model_.state_dict()), v0, 0

        for ep in range(1, args.epochs + 1):
            clf.model_.train()
            tot, n = 0.0, 0
            t0 = time.time()
            for X_tr, X_te, y_tr, y_te, cat_ix, confs in loader:
                clf.fit_from_preprocessed(X_tr, y_tr, cat_ix, confs)
                logits = clf.forward(X_te, return_logits=True)
                # logits: (batch, n_classes, n_query) ; y_te: (batch, n_query)
                # -- the K-dimensional form cross_entropy accepts directly
                loss = F.cross_entropy(logits, y_te.long().to(logits.device))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(clf.model_.parameters(), 1.0)
                opt.step()
                tot += float(loss.detach()); n += 1
            clf.model_.eval()
            v = val_score(clf)
            train_log.append({"fold": r, "epoch": ep, "train_loss": tot / max(n, 1),
                              "val_fewshot_auroc": v})
            print(f"    epoch {ep}  loss {tot / max(n, 1):.4f}  val few-shot AUROC {v:.4f}  "
                  f"({time.time() - t0:.0f}s, {n} steps)", flush=True)
            if v > best_val:
                best_val, best_ep = v, ep
                best_state = copy.deepcopy(clf.model_.state_dict())
            save_csv(pd.DataFrame(train_log), RESULTS / f"{args.out}_trainlog.csv")
        clf.model_.load_state_dict(best_state)
        print(f"    selected epoch {best_ep} on validation countries (val AUROC {best_val:.4f})",
              flush=True)

        # ---- held-out evaluation: stock vs fine-tuned, identical protocol ------
        def factory_ft():
            return clone_model_for_evaluation(clf, eval_args, TabPFNClassifier)

        t0 = time.time()
        d_stock = fewshot_eval(factory_stock, src, tgt, test_countries, KS, N_REPS,
                               SEED + 977 * r, "TabPFN-stock")
        d_ft = fewshot_eval(factory_ft, src, tgt, test_countries, KS, N_REPS,
                            SEED + 977 * r, "TabPFN-finetuned")
        for d in (d_stock, d_ft):
            d["fold"] = r; d["selected_epoch"] = best_ep
        all_rows += [d_stock, d_ft]
        res = pd.concat(all_rows, ignore_index=True)
        save_csv(res, RESULTS / f"{args.out}.csv")
        piv = res[res.fold == r].groupby(["regime", "model", "K"])["auroc"].mean().unstack("K")
        print(f"    test-fold few-shot AUROC ({time.time() - t0:.0f}s):\n"
              + piv.round(4).to_string(), flush=True)

    # ---------------------------------------------------------- summary -----
    res = pd.concat(all_rows, ignore_index=True)
    save_csv(res, RESULTS / f"{args.out}.csv")
    print("\n=== STOCK vs FINE-TUNED, macro over countries ===")
    piv = res.groupby(["regime", "model", "K"])[["auroc", "brier", "ece"]].mean()
    print(piv.round(4).to_string())

    from scipy.stats import wilcoxon
    key = ["fold", DOMAIN, "regime", "K", "rep"]
    a = res[res.model == "TabPFN-stock"].set_index(key)["auroc"]
    b = res[res.model == "TabPFN-finetuned"].set_index(key)["auroc"]
    j = pd.concat([a.rename("stock"), b.rename("ft")], axis=1).dropna().reset_index()
    tests = []
    for (regime, K), g in j.groupby(["regime", "K"]):
        # pair at the country level (average reps) so countries are the unit
        gc = g.groupby(DOMAIN)[["stock", "ft"]].mean()
        diff = gc["ft"] - gc["stock"]
        try:
            _, p = wilcoxon(gc["ft"], gc["stock"])
        except ValueError:
            p = np.nan
        tests.append({"regime": regime, "K": K, "n_countries": len(gc),
                      "stock": gc["stock"].mean(), "finetuned": gc["ft"].mean(),
                      "mean_diff": diff.mean(), "wilcoxon_p": p,
                      "n_countries_improved": int((diff > 0).sum())})
    tt = pd.DataFrame(tests)
    save_csv(tt, RESULTS / f"{args.out}_tests.csv")
    print("\n=== paired over countries (fine-tuned minus stock) ===")
    print(tt.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
