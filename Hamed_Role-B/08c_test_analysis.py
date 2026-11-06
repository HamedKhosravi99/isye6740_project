"""Stage 6c — test results: the two pre-registered Holm families, descriptive tables, figures.

    python Hamed_Role-B/08c_test_analysis.py        # after 08a and 08b

Family 1 — does space help (RQ2/RQ3)? On test_common, metrics Brier and RMSE:
    LightGBM: + nearest − own, + upwind − own, + upwind − + nearest at H = 1, 3, 6, 12, 24
    random forest: the same three at H = 6;   TabICL: + nearest − own at H = 6
    → 19 contrasts × 2 metrics = 38 tests, Holm within the family.
Family 2 — cold start (N2), H = 6, Brier, at K = 24, 72, 168:
    G1 − G0, G1' − G0 (do the K hours help?), T1 − G1 (same information, other family)
    → 9 tests, Holm within the family; p-values from a bootstrap over the 12 episodes (all
    blocks of an episode share one fitted history), the shared scorer's alongside.
Everything else is descriptive. Writes results/test_*.csv, results/TEST_RESULTS.md, figures.
"""
from __future__ import annotations

import math
import os

os.environ["OMP_NUM_THREADS"] = "1"           # parallel workers, one thread each
from concurrent.futures import ProcessPoolExecutor   # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

from common import HERE, RESULTS, VARIANTS, log   # noqa: E402
from src import data              # noqa: E402
from src.score import PRED_DIR, SEASONS, _metrics, compare, holm, score   # noqa: E402

FIG = HERE / "figures"
WORKERS = int(os.environ.get("B_THREADS", "8"))
DESCRIPTIVE_BOOT = 50          # point estimates are what the descriptive tables report
HORIZONS = (1, 3, 6, 12, 24)
PAIRS = (("nearest", "own"), ("upwind", "own"), ("upwind", "nearest"))
F = lambda x: f"{x:.4f}"   # noqa: E731


def runs(family: str, variant: str, h: int, split: str) -> list:
    seeds = sorted(PRED_DIR.glob(f"{family}_{variant}__H{h}__{split}__s*.parquet"))
    one = PRED_DIR / f"{family}_{variant}__H{h}__{split}.parquet"
    return seeds or ([one] if one.exists() else [])


def parallel(fn, tasks):
    with ProcessPoolExecutor(WORKERS) as ex:
        return list(ex.map(fn, tasks))


def contrast_rows(family: str, h: int, a: str, b: str, split="test_common", **kw) -> list:
    fa, fb = runs(family, a, h, split), runs(family, b, h, split)
    c = compare(fa, fb, **kw)
    light = {**kw, "n_boot": 2}         # seed spread needs point estimates only
    sd_a = score(fa, **light).summary.get("seed_sd") if len(fa) > 1 else None
    sd_b = score(fb, **light).summary.get("seed_sd") if len(fb) > 1 else None
    out = []
    for metric, r in c.iterrows():
        out.append({"model": family, "horizon": h, "contrast": f"{a} - {b}", "metric": metric,
                    "a": r["a"], "b": r["b"], "diff": r["diff"], "se": r["se"],
                    "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p": r["p"],
                    "seed_sd_a": None if sd_a is None else sd_a.get(metric),
                    "seed_sd_b": None if sd_b is None else sd_b.get(metric), "n_seeds": len(fa)})
    return out


def _contrast(task):
    return contrast_rows(*task[:4], **task[4])


def family1() -> pd.DataFrame:
    tasks = [("lgbm", h, a, b, {}) for h in HORIZONS for a, b in PAIRS]
    tasks += [("rf", 6, a, b, {}) for a, b in PAIRS] + [("tabicl", 6, "nearest", "own", {})]
    rows = [r for out in parallel(_contrast, tasks) for r in out]
    df = pd.DataFrame(rows)
    fam = df["metric"].isin(["brier", "rmse"])
    df.loc[fam, "p_holm"] = holm(df.loc[fam, "p"])
    df.to_csv(RESULTS / "test_family1_space.csv", index=False)
    return df


def episode_bootstrap(fa, fb, K: int, n_boot: int = 2000, seed: int = 6740) -> dict:
    """Brier difference a − b, county-mean, resampling the 12 episodes."""
    eps = data.cold_start(K, 6)["episodes"]
    ep_of = {o: e for e, ep in enumerate(eps) for o in ep["eval"]}
    stats = []
    for f in (fa, fb):
        x = pd.read_parquet(f)
        idx = data.raw()["time"].get_indexer(pd.DatetimeIndex(x["origin_time"]))
        x["episode"] = [ep_of[i] for i in idx]
        x["se"] = (x["p_occ"] - x["y_occ"].astype(float)) ** 2
        g = x.groupby(["county_id", "episode"])["se"].agg(["sum", "count"]).unstack("episode")
        stats.append((g["sum"].to_numpy(), g["count"].to_numpy()))
    rng = np.random.default_rng(seed)
    w = np.vstack([np.ones(len(eps)), rng.multinomial(len(eps), np.full(len(eps), 1 / len(eps)),
                                                      size=n_boot)])
    def macro(s, n):
        return ((s @ w.T) / (n @ w.T)).mean(0)          # [R] county mean of Brier
    d = macro(*stats[0]) - macro(*stats[1])
    se = float(d[1:].std(ddof=1))
    lo, hi = np.percentile(d[1:], [2.5, 97.5])
    p = math.erfc(abs(d[0]) / se / math.sqrt(2)) if se > 0 else float(d[0] == 0)
    return {"diff": d[0], "se_episode": se, "ci_low_episode": lo, "ci_high_episode": hi,
            "p_episode": p}


def family2() -> pd.DataFrame:
    rows = []
    names = {"G0": ("lgbm", "g0"), "G1": ("lgbm", "g1"), "G1'": ("lgbm", "g1p"),
             "T0": ("tabicl", "t0"), "T1": ("tabicl", "t1")}
    path = lambda m, K: PRED_DIR / f"{names[m][0]}_{names[m][1]}__H6__cold{K}.parquet"  # noqa: E731
    for K in (24, 72, 168):
        for a, b, pre in (("G1", "G0", True), ("G1'", "G0", True), ("T1", "G1", True),
                          ("T0", "G0", False), ("T1", "G0", False), ("T1", "G1'", False)):
            eb = episode_bootstrap(path(a, K), path(b, K), K)
            sc = compare(path(a, K), path(b, K)).loc["brier"]
            rows.append({"K": K, "contrast": f"{a} - {b}", "preregistered": pre,
                         "brier_a": sc["a"], "brier_b": sc["b"], **eb,
                         "p_week_blocks": sc["p"]})
    df = pd.DataFrame(rows)
    pre = df["preregistered"]
    df.loc[pre, "p_holm"] = holm(df.loc[pre, "p_episode"])
    df.to_csv(RESULTS / "test_family2_coldstart.csv", index=False)
    return df


def _score_row(task):
    fam, v, h, split = task
    r = runs(fam, v, h, split)
    if not r:
        return None
    s = score(r, n_boot=DESCRIPTIVE_BOOT).summary["value"]
    return {"model": fam, "variant": v, "horizon": h, "split": split, "n_seeds": len(r),
            **s.to_dict()}


def _season(task):
    a, b, season = task
    return [{**r, "season": season} for r in contrast_rows("lgbm", 6, a, b, season=season)]


def descriptive() -> dict:
    out = {}
    tasks = [(fam, v, h, split) for fam in ("lgbm", "rf", "tabicl") for v in VARIANTS
             for h in HORIZONS for split in ("test_common", "test", "spatial")]
    out["scores"] = pd.DataFrame([r for r in parallel(_score_row, tasks) if r is not None])
    out["scores"].to_csv(RESULTS / "test_scores.csv", index=False)
    log("descriptive scores done")
    tasks = [(a, b, season) for a, b in PAIRS for season in SEASONS]
    out["seasons"] = pd.DataFrame([r for rs in parallel(_season, tasks) for r in rs])
    out["seasons"].to_csv(RESULTS / "test_lgbm_space_by_season.csv", index=False)
    # upwind vs nearest where upwind did not fall back to nearest (seed-averaged)
    d = data.load("test_common", 6)
    keep = ~d["upwind_outside"].ravel()
    frames = {}
    for v in ("nearest", "upwind"):
        fs = [pd.read_parquet(f) for f in runs("lgbm", v, 6, "test_common")]
        f = fs[0].copy()
        f["p_occ"] = np.mean([x["p_occ"] for x in fs], 0)
        f["mu_total"] = np.mean([x["mu_total"] for x in fs], 0)
        order = {c: i for i, c in enumerate(d["county_id"])}
        f = f.rename(columns={"y_total": "y_true", "y_occ": "occ_true"})
        f["county"] = f["county_id"].map(order)
        rowpos = (pd.Index(d["origin_time"]).get_indexer(f["origin_time"]) * 159 + f["county"])
        frames[v] = f[keep[rowpos.to_numpy()]].sort_values(["county", "origin_time"]).reset_index(drop=True)
    q99 = float(np.quantile(d["y_total"], 0.99))
    per = {v: _metrics(frames[v], q99, 1000)[0] for v in frames}
    rows = []
    for m in ("brier", "rmse", "auroc"):
        dd = np.nanmean(per["upwind"][m], 1) - np.nanmean(per["nearest"][m], 1)
        lo, hi = np.percentile(dd[1:], [2.5, 97.5])
        rows.append({"metric": m, "diff_upwind_minus_nearest": dd[0], "ci_low": lo, "ci_high": hi,
                     "rows": len(frames["upwind"]), "share_of_rows": float(keep.mean())})
    out["nonfallback"] = pd.DataFrame(rows)
    out["nonfallback"].to_csv(RESULTS / "test_upwind_vs_nearest_nonfallback.csv", index=False)
    return out


def figures(f1: pd.DataFrame, f2: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, metric in zip(axes, ("brier", "rmse")):
        g = f1[(f1["model"] == "lgbm") & (f1["metric"] == metric)]
        for contrast, gc in g.groupby("contrast"):
            ax.errorbar(gc["horizon"], gc["diff"], yerr=[gc["diff"] - gc["ci_low"],
                        gc["ci_high"] - gc["diff"]], marker="o", capsize=3, label=contrast)
        ax.axhline(0, color="k", lw=0.8); ax.set_xscale("log"); ax.set_xticks(HORIZONS)
        ax.set_xticklabels(HORIZONS); ax.set_xlabel("horizon (h)")
        ax.set_title(f"LightGBM: Δ{metric} on test (negative = better)")
    axes[0].legend(fontsize=7); fig.tight_layout()
    fig.savefig(FIG / "test_space_by_horizon.png", dpi=150); plt.close(fig)
    from matplotlib.ticker import NullFormatter
    Ks = (24, 72, 168)
    COLOURS = {"G0": "C0", "G1": "C1", "G1'": "C2", "T0": "C4", "T1": "C3"}
    def brier_of(m, K):
        r = f2[f2["K"] == K]
        if m == "G0":
            return r[r["contrast"] == "G1 - G0"]["brier_b"].iloc[0]
        return r[r["contrast"].str.startswith(m + " -")]["brier_a"].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, methods, title in ((axes[0], ("G0", "G1", "G1'", "T1"), "zoomed: T0 left out"),
                               (axes[1], ("G0", "T0"), "T0: TabICL on the K hours only")):
        for m in methods:
            ax.plot(Ks, [brier_of(m, K) for K in Ks], marker="o", label=m, color=COLOURS[m])
        ax.set_xscale("log"); ax.set_xticks(Ks); ax.set_xticklabels(Ks)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("K labelled hours of the new county"); ax.set_ylabel("Brier (test episodes)")
        ax.set_title(title, fontsize=10); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "test_coldstart_by_K.png", dpi=150); plt.close(fig)


def summary_md(f1, f2, desc):
    lines = ["# Role B — test results (2022, touched once)", "",
             "Generated by `Hamed_Role-B/08c_test_analysis.py`. Negative Δ Brier / Δ RMSE = the first "
             "model is better. p_holm: Holm within the pre-registered family.", "",
             "## Family 1 — does space help? (test_common)", ""]
    t = f1[f1["metric"].isin(["brier", "rmse"])][
        ["model", "horizon", "contrast", "metric", "a", "b", "diff", "ci_low", "ci_high", "p",
         "p_holm"]]
    lines += [t.to_markdown(index=False, floatfmt=".4f"), "",
              "## Family 2 — cold start (N2, H = 6, Brier, episode bootstrap)", "",
              f2[["K", "contrast", "preregistered", "brier_a", "brier_b", "diff",
                  "ci_low_episode", "ci_high_episode", "p_episode", "p_holm",
                  "p_week_blocks"]].to_markdown(index=False, floatfmt=".4f"), "",
              "## Upwind vs nearest where upwind did not fall back", "",
              desc["nonfallback"].to_markdown(index=False, floatfmt=".4f"), ""]
    (RESULTS / "TEST_RESULTS.md").write_text("\n".join(lines))


def main():
    import sys
    if "--figures-only" in sys.argv:          # redraw from the saved tables
        figures(pd.read_csv(RESULTS / "test_family1_space.csv"),
                pd.read_csv(RESULTS / "test_family2_coldstart.csv"))
        return
    from src.score import truth
    for h in HORIZONS:                      # load once; forked workers share it
        for split in ("test_common", "test"):
            truth(split, h)
    log("caches warm")
    f1 = family1()
    log("family 1:\n" + f1[f1["metric"].isin(["brier", "rmse"])][
        ["model", "horizon", "contrast", "metric", "diff", "ci_low", "ci_high", "p_holm"]]
        .to_string(index=False, float_format=F))
    f2 = family2()
    log("family 2:\n" + f2.to_string(index=False, float_format=F))
    desc = descriptive()
    figures(f1, f2)
    summary_md(f1, f2, desc)
    log("done")


if __name__ == "__main__":
    main()
