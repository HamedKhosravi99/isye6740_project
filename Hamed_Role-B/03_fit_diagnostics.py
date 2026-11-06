"""Stage 2 — how the trees fit the data (the instructor's question), on validation.

    python Hamed_Role-B/03_fit_diagnostics.py        # after 01, 01b and 02

Honest validation: the 13 validation weeks are split into alternating halves — early stopping
on weeks 0, 2, …, 12 and reporting on weeks 1, 3, …, 11 — so the numbers here are not
inflated by early stopping on the rows they are reported on.

1. Space on honest validation, own / + nearest / + upwind (3 seeds), on all rows and on the
   hours where upwind did not fall back to nearest.
2. Learning curves (classifier): 1, 3, 10, 30, 100 % of training origins.
3. Train vs validation log loss over boosting rounds.
4. TreeSHAP (LightGBM's pred_contrib): 10 k validation rows; seasons from 12 k training rows
   (validation has ~3 weeks per season); horizons 1 / 6 / 24 h; dependence for the top features.
5. Reliability per family and residuals by observed intensity, from the validation files.
6. Random forest: grouped permutation importance.

Writes results/fit_*.csv and figures/fit_*.png.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402
from sklearn.metrics import roc_auc_score   # noqa: E402

from common import (HERE, RESULTS, SEEDS, THREADS, VARIANTS, Timer, brier, features,  # noqa: E402
                    fit_lgbm, log, read_json)
from src import data                 # noqa: E402
from src.score import PRED_DIR, SEASONS, _metrics   # noqa: E402

FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
H = 6
N_CTY = 159
NBR_PREFIX = ("n1_", "n2_", "n3_", "n4_", "n5_", "nmean_")


def group_of(f: str) -> str:
    if f.startswith(NBR_PREFIX) or f == "upwind_outside":
        return "neighbour rain"
    if f.startswith("tp_"):
        return "own rain"
    if f.startswith(("hour_", "doy_")):
        return "calendar"
    if f in data.PHYSICAL:
        return "static"
    return "other variables"


def val_halves(origin_time: pd.Series) -> np.ndarray:
    """0 for early-stopping weeks, 1 for reporting weeks (alternating validation weeks)."""
    o = data.origins("val")
    starts = o[np.r_[0, np.flatnonzero(np.diff(o) > 1) + 1]]
    idx = data.raw()["time"].get_indexer(pd.DatetimeIndex(origin_time))
    week = np.searchsorted(starts, idx, side="right") - 1
    return week % 2


def county_auroc(p, y) -> float:
    p, y = np.asarray(p).reshape(-1, N_CTY), np.asarray(y).reshape(-1, N_CTY)
    return float(np.nanmean([roc_auc_score(y[:, c], p[:, c]) if 0 < y[:, c].mean() < 1
                             else np.nan for c in range(N_CTY)]))


def frame(t: dict, p, mu, rows) -> pd.DataFrame:
    """The scorer's internal row format for a subset of rows (built from the loader, so no
    validation step is needed)."""
    k = t["keys"].iloc[rows]
    order = {c: i for i, c in enumerate(data.raw()["county_id"])}
    m = pd.DataFrame({"origin_time": k["origin_time"].to_numpy(),
                      "county_id": k["county_id"].to_numpy(),
                      "p_occ": np.asarray(p)[rows], "mu_total": np.asarray(mu)[rows],
                      "y_true": t["y_total"][rows], "occ_true": t["y_occ"][rows]})
    m["county"] = m["county_id"].map(order)
    return m.sort_values(["county", "origin_time"]).reset_index(drop=True)


def honest_space(sel):
    """own / nearest / upwind with early stopping on half the validation weeks, scored on the
    other half; all rows and non-fallback rows; paired week-bootstrap differences."""
    preds, keep = {}, None
    for v in VARIANTS:
        tr, va = features("train", H, v), features("val", H, v)
        half = val_halves(va["keys"]["origin_time"])
        es, rep = half == 0, half == 1
        ps, mus = [], []
        for seed in SEEDS:
            t = Timer()
            b, _, best, _ = fit_lgbm(tr["Xn"], tr["y_occ"], va["Xn"][es], va["y_occ"][es],
                                     sel[v]["occ"]["config"], "occ", seed=seed)
            ps.append(b.predict(va["Xn"], num_iteration=best))
            b, _, best, _ = fit_lgbm(tr["Xn"], tr["y_total"], va["Xn"][es], va["y_total"][es],
                                     sel[v]["amount"]["config"], "amount", seed=seed)
            mus.append(b.predict(va["Xn"], num_iteration=best))
            log(f"honest {v:8s} seed {seed} ({t})")
        preds[v] = (np.mean(ps, 0), np.mean(mus, 0))
        if v == "upwind":
            keep = rep & (va["X"]["upwind_outside"].to_numpy() == 0)
        base = va
    rep = val_halves(base["keys"]["origin_time"]) == 1
    q99 = float(np.quantile(base["y_total"], 0.99))
    rows = []
    for subset, mask in (("all rows", rep), ("upwind not fallen back", keep)):
        idx = np.flatnonzero(mask)
        per = {v: _metrics(frame(base, *preds[v], idx), q99, 1000)[0] for v in VARIANTS}
        for a, b in (("nearest", "own"), ("upwind", "own"), ("upwind", "nearest")):
            for metric in ("brier", "auroc", "rmse"):
                d = np.nanmean(per[a][metric], 1) - np.nanmean(per[b][metric], 1)
                lo, hi = np.percentile(d[1:], [2.5, 97.5])
                rows.append({"subset": subset, "rows": len(idx), "contrast": f"{a} - {b}",
                             "metric": metric, "diff": d[0], "ci_low": lo, "ci_high": hi})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "fit_honest_space.csv", index=False)
    return out


def learning_curves(sel):
    rows = []
    rng = np.random.default_rng(0)
    for v in VARIANTS:
        tr, va = features("train", H, v), features("val", H, v)
        half = val_halves(va["keys"]["origin_time"])
        es, rep = half == 0, half == 1
        n_orig = len(tr["Xn"]) // N_CTY
        order = rng.permutation(n_orig) if v == "own" else order   # noqa: F821
        for frac in (0.01, 0.03, 0.1, 0.3, 1.0):
            keep = np.sort(order[: max(1, int(frac * n_orig))])
            r = (keep[:, None] * N_CTY + np.arange(N_CTY)).ravel()
            b, _, best, _ = fit_lgbm(tr["Xn"][r], tr["y_occ"][r], va["Xn"][es], va["y_occ"][es],
                                     sel[v]["occ"]["config"], "occ")
            p = b.predict(va["Xn"][rep], num_iteration=best)
            rows.append({"variant": v, "fraction": frac, "train_origins": len(keep),
                         "brier": brier(p, va["y_occ"][rep]),
                         "auroc": county_auroc(p, va["y_occ"][rep]), "trees": best})
            log(f"learning curve {v:8s} {frac:5.0%}: brier {rows[-1]['brier']:.5f} "
                f"auroc {rows[-1]['auroc']:.4f}")
    lc = pd.DataFrame(rows)
    lc.to_csv(RESULTS / "fit_learning_curves.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, m in zip(axes, ("brier", "auroc")):
        for v, g in lc.groupby("variant"):
            ax.plot(g["train_origins"], g[m], marker="o", label=v)
        ax.set_xscale("log"); ax.set_xlabel("training origins (× 159 counties)"); ax.set_title(m)
    axes[0].legend(); fig.tight_layout()
    fig.savefig(FIG / "fit_learning_curves.png", dpi=150); plt.close(fig)


def gap_and_shap(sel):
    rng = np.random.default_rng(1)
    shap_rows, gap_rows, models = [], [], {}
    for v in VARIANTS:
        tr, va = features("train", H, v), features("val", H, v)
        b, _, best, hist = fit_lgbm(tr["Xn"], tr["y_occ"], va["Xn"], va["y_occ"],
                                    sel[v]["occ"]["config"], "occ", record=True)
        models[v] = (b, best)
        for it, (a, c) in enumerate(zip(hist["train"]["binary_logloss"],
                                        hist["val"]["binary_logloss"]), start=1):
            gap_rows.append({"variant": v, "iteration": it, "train_logloss": a,
                             "val_logloss": c, "best_iteration": best})
        names = va["feature_names"]
        s = rng.choice(len(va["Xn"]), 10_000, replace=False)
        cv = b.predict(va["Xn"][s], num_iteration=best, pred_contrib=True)[:, :-1]
        for f, x in zip(names, np.abs(cv).mean(0)):
            shap_rows.append({"variant": v, "horizon": H, "season": "all (val)", "feature": f,
                              "group": group_of(f), "mean_abs_shap": x})
        month = tr["keys"]["origin_time"].dt.month.to_numpy()
        for season, months in SEASONS.items():
            pool = np.flatnonzero(np.isin(month, months))
            st = rng.choice(pool, 3_000, replace=False)
            ct = b.predict(tr["Xn"][st], num_iteration=best, pred_contrib=True)[:, :-1]
            for f, x in zip(names, np.abs(ct).mean(0)):
                shap_rows.append({"variant": v, "horizon": H, "season": f"{season} (train)",
                                  "feature": f, "group": group_of(f), "mean_abs_shap": x})
        if v != "own":       # dependence plots for the top 3 features of the with-space models
            top = np.argsort(-np.abs(cv).mean(0))[:3]
            fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
            for ax, j in zip(axes, top):
                ax.scatter(va["Xn"][s, j], cv[:, j], s=2, alpha=0.3)
                ax.set_xlabel(names[j]); ax.set_ylabel("SHAP (log-odds)")
            fig.suptitle(f"LightGBM + {v}: top features"); fig.tight_layout()
            fig.savefig(FIG / f"fit_shap_dependence_{v}.png", dpi=150); plt.close(fig)
        log(f"SHAP {v} done")
    gap = pd.DataFrame(gap_rows)
    gap.to_csv(RESULTS / "fit_train_val_gap.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for v, g in gap.groupby("variant"):
        ax.plot(g["iteration"], g["train_logloss"], ls="--", label=f"{v} train")
        ax.plot(g["iteration"], g["val_logloss"], label=f"{v} val")
    ax.set_xlabel("boosting round"); ax.set_ylabel("log loss"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fit_train_val_gap.png", dpi=150); plt.close(fig)
    for h in (1, 24):
        for v in VARIANTS:
            tr, va = features("train", h, v), features("val", h, v)
            b, _, best, _ = fit_lgbm(tr["Xn"], tr["y_occ"], va["Xn"], va["y_occ"],
                                     sel[v]["occ"]["config"], "occ")
            s = rng.choice(len(va["Xn"]), 10_000, replace=False)
            cv = b.predict(va["Xn"][s], num_iteration=best, pred_contrib=True)[:, :-1]
            for f, x in zip(va["feature_names"], np.abs(cv).mean(0)):
                shap_rows.append({"variant": v, "horizon": h, "season": "all (val)",
                                  "feature": f, "group": group_of(f), "mean_abs_shap": x})
    shap = pd.DataFrame(shap_rows)
    shap.to_csv(RESULTS / "fit_shap.csv", index=False)
    grp = (shap.groupby(["variant", "horizon", "season", "group"])["mean_abs_shap"].sum()
           .unstack("group"))
    grp = grp.div(grp.sum(1), axis=0)
    grp.to_csv(RESULTS / "fit_shap_groups.csv")
    return grp


def reliability_and_extremes():
    """From whatever H = 6 validation files exist (LightGBM, RF, TabICL), seed 0."""
    rows_r, rows_e = [], []
    for path in sorted(PRED_DIR.glob(f"*__H{H}__val__s0.parquet")):
        fam_var = path.name.split("__")[0]
        f = pd.read_parquet(path)
        if f["p_occ"].notna().all():
            b = np.clip((f["p_occ"] * 10).astype(int), 0, 9)
            for k, g in f.groupby(b):
                rows_r.append({"model": fam_var, "bin": k, "mean_p": g["p_occ"].mean(),
                               "observed": g["y_occ"].mean(), "n": len(g)})
        if f["mu_total"].notna().all():
            wet = f[f["y_total"] > 0.1]
            dec = pd.qcut(wet["y_total"], 10, labels=False, duplicates="drop")
            for k, g in wet.groupby(dec):
                rows_e.append({"model": fam_var, "decile": int(k), "mean_observed": g["y_total"].mean(),
                               "mean_forecast": g["mu_total"].mean(),
                               "mean_error": (g["mu_total"] - g["y_total"]).mean()})
    rel, ext = pd.DataFrame(rows_r), pd.DataFrame(rows_e)
    rel.to_csv(RESULTS / "fit_reliability_val.csv", index=False)
    ext.to_csv(RESULTS / "fit_residual_by_intensity_val.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for m, g in rel.groupby("model"):
        axes[0].plot(g["mean_p"], g["observed"], marker="o", ms=3, label=m)
    axes[0].plot([0, 1], [0, 1], "k:", lw=1)
    axes[0].set_xlabel("forecast probability"); axes[0].set_ylabel("observed frequency")
    axes[0].set_title("reliability (val, 6 h)"); axes[0].legend(fontsize=6)
    for m, g in ext.groupby("model"):
        axes[1].plot(g["mean_observed"], g["mean_error"], marker="o", ms=3, label=m)
    axes[1].axhline(0, color="k", lw=0.8); axes[1].set_xscale("log")
    axes[1].set_xlabel("observed 6-h total (wet deciles, mm)"); axes[1].set_ylabel("mean error, mm")
    axes[1].set_title("error by rain intensity (val)")
    fig.tight_layout(); fig.savefig(FIG / "fit_reliability_extremes.png", dpi=150); plt.close(fig)


def rf_permutation(variant):
    from sklearn.ensemble import RandomForestClassifier
    rf_sel = read_json(RESULTS / "rf_selected.json")
    tr, va = features("train", H, variant), features("val", H, variant)
    m = RandomForestClassifier(n_estimators=200, max_samples=0.1, n_jobs=THREADS, random_state=0,
                               **rf_sel[variant]["occ"]["config"])
    m.fit(tr["Xn"], tr["y_occ"])
    rng = np.random.default_rng(3)
    s = rng.choice(len(va["Xn"]), 40_000, replace=False)
    X, y = va["Xn"][s].copy(), va["y_occ"][s]
    base = brier(m.predict_proba(X)[:, 1], y)
    groups = pd.Series([group_of(f) for f in va["feature_names"]])
    rows = []
    for g in groups.unique():
        cols = np.flatnonzero(groups == g)
        deltas = []
        for _ in range(3):
            Xp = X.copy()
            Xp[:, cols] = Xp[rng.permutation(len(Xp))][:, cols]     # permute the group jointly
            deltas.append(brier(m.predict_proba(Xp)[:, 1], y) - base)
        rows.append({"variant": variant, "group": g, "brier_increase": float(np.mean(deltas)),
                     "sd": float(np.std(deltas))})
    pd.DataFrame(rows).to_csv(RESULTS / f"fit_rf_permutation_{variant}.csv", index=False)


def main():
    sel = read_json(RESULTS / "lgbm_selected.json")
    t = Timer()
    hs = honest_space(sel)
    log("honest validation, space contrasts:\n" + hs.to_string(
        index=False, float_format=lambda x: f"{x:.5f}"))
    learning_curves(sel)
    grp = gap_and_shap(sel)
    log("SHAP share by group:\n" + grp.to_string(float_format=lambda x: f"{x:.3f}"))
    reliability_and_extremes()
    for v in ("own", "nearest"):
        rf_permutation(v)
    log(f"done ({t})")


if __name__ == "__main__":
    main()
