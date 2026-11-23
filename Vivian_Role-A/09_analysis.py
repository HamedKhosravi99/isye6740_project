"""Tables and figures from the Role A prediction files.

    python Vivian_Role-A/09_analysis.py              # validation (while developing)
    python Vivian_Role-A/09_analysis.py test_common  # after the single test run
    python Vivian_Role-A/09_analysis.py rq4          # held-out counties (spatial folds)

Everything goes through the shared scorer (per county → mean, weekly block bootstrap shared
across files). The pre-registered contrasts and their Holm families are common.PREREG, copied
into results/frozen.json before the test run. Outputs: results/*_<split>.csv,
results/RESULTS_<split>.md, figures/*_<split>.png.
"""
from __future__ import annotations

import math
import sys

import numpy as np
import pandas as pd

from common import (FIGURES, PREREG, RESULTS, S, SEASONS, contrast, data, evaluate, files, log,
                    md_table, score_row, warm)

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "val"
PAIRS = [(("X", "local"), ("X", "own")), (("X", "global"), ("X", "own")),
         (("X", "both"), ("X", "local")), (("X", "both"), ("X", "global")),
         (("X", "both"), ("X", "own"))]
LADDER = ["rainonly", "rainonly-regime", "rainonly-state", "own", "regime", "state", "grain",
          "global", "local", "both"]
LADDER_TEXT = {"rainonly": "own rain history", "rainonly-regime": "own rain + regimes",
               "rainonly-state": "own rain + state EOFs", "own": "all own variables (control)",
               "regime": "control + regimes", "state": "control + state EOFs",
               "grain": "control + statewide rain EOFs", "global": "control + all global",
               "local": "control + nearest-5 rain", "both": "control + local + global"}


def models_present(split: str) -> list[tuple]:
    seen = {}
    for p in sorted(S.PRED_DIR.glob(f"*__{split}*.parquet")):
        m = S.parse_name(p)
        if m["split"] == split and m["family"] in ("baseline", "glm", "moe", "lowrank", "hgb"):
            seen[(m["family"], m["variant"], m["horizon"])] = True
    return sorted(seen)


def holm_family(name: str, split: str) -> pd.DataFrame:
    fam = PREREG[name]
    rows = []
    for a, b in fam["contrasts"]:
        for h in fam["horizons"]:
            rows += [r for r in contrast(tuple(a), tuple(b), h, split) if r["metric"] in fam["metrics"]]
    df = pd.DataFrame(rows)
    df["p_holm"] = S.holm(df["p"].to_numpy())
    return df


def season_family(split: str) -> pd.DataFrame:
    fam = PREREG["family2_season"]
    rows = []
    for a, b in fam["contrasts"]:
        for h in fam["horizons"]:
            r = {s: next(x for x in contrast(tuple(a), tuple(b), h, split, season=s)
                         if x["metric"] == "brier") for s in ("JJA", "DJF")}
            d = r["JJA"]["skill"] - r["DJF"]["skill"]
            se = math.hypot(r["JJA"]["skill_se"], r["DJF"]["skill_se"])
            rows.append({"a": r["JJA"]["a"], "b": r["JJA"]["b"], "horizon": h,
                         "skill_JJA": r["JJA"]["skill"], "skill_DJF": r["DJF"]["skill"],
                         "diff_JJA_minus_DJF": d, "se": se,
                         "p": math.erfc(abs(d) / se / math.sqrt(2))})
    df = pd.DataFrame(rows)
    df["p_holm"] = S.holm(df["p"].to_numpy())
    return df


def by_season(split: str) -> pd.DataFrame:
    rows = []
    for fam in ("hgb", "glm"):
        for h in data.HORIZONS:
            for s in (None,) + SEASONS:
                for a, b in PAIRS:
                    rows += contrast((fam, a[1]), (fam, b[1]), h, split, season=s)
        log(f"season contrasts: {fam} done")
    return pd.DataFrame(rows)


def ladder(split: str) -> pd.DataFrame:
    rows = []
    for fam in ("glm", "hgb"):
        for v in LADDER:
            if not files(fam, v, 6, split)[0].exists():
                continue
            r = score_row(fam, v, 6, split)
            ref = "rainonly" if v.startswith("rainonly") else "own"
            if v != ref:
                c = {x["metric"]: x for x in contrast((fam, v), (fam, ref), 6, split)}
                r.update(vs=ref, d_brier=c["brier"]["diff"], d_brier_lo=c["brier"]["ci_low"],
                         d_brier_hi=c["brier"]["ci_high"], p_brier=c["brier"]["p"],
                         d_rmse=c["rmse"]["diff"], p_rmse=c["rmse"]["p"])
            rows.append(r)
    return pd.DataFrame(rows)


def rq4() -> pd.DataFrame:
    """RQ4: the four boosted variants on held-out counties (five spatial folds, 6 h, seed 0),
    beside the same seed's ordinary test_common file."""
    rows = []
    for v in ("own", "local", "global", "both"):
        r = score_row("hgb", v, 6, "spatial")
        t = S.score(S.pred_path("hgb", v, 6, "test_common", 0)).summary["value"]
        row = {"variant": v, "brier_heldout": r["brier"], "brier_temporal_s0": t["brier"],
               "rmse_heldout": r["rmse"], "rmse_temporal_s0": t["rmse"],
               "auroc_heldout": r["auroc"], "auroc_temporal_s0": t["auroc"]}
        if v != "own":
            c = {x["metric"]: x for x in contrast(("hgb", v), ("hgb", "own"), 6, "spatial")}
            row.update(d_brier_vs_own=c["brier"]["diff"], d_brier_lo=c["brier"]["ci_low"],
                       d_brier_hi=c["brier"]["ci_high"], p_brier=c["brier"]["p"],
                       d_rmse_vs_own=c["rmse"]["diff"], p_rmse=c["rmse"]["p"])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "rq4_spatial.csv", index=False)
    return df


# ------------------------------------------------------------------ figures

def figures(split, scores, seas, lad):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plots import CAT, CMAP_DIV, INK2, MUTED, NEUTRAL, county_map, end_labels, style
    style()
    hs = list(data.HORIZONS)
    xs = np.arange(len(hs))
    tag = "validation" if split == "val" else "2022 test"

    # 1. N4: relative Brier gain over the own-history control, by horizon and season
    lines = [("local", "+ local (rain at nearest 5 cells)", CAT[0]),
             ("global", "+ global (statewide rain and state)", CAT[1]), ("both", "+ both", CAT[2])]
    fig, axes = plt.subplots(2, 5, figsize=(14.5, 6.2), sharey="row", sharex=True)
    point = 100 * seas.loc[(seas["metric"] == "brier") & seas["b"].str.endswith("_own"), "skill"]
    ylim = (min(-5.0, point.min() - 3), point.max() + 6)          # bands may run off the panel
    for i, (fam, famname) in enumerate((("hgb", "boosted trees"), ("glm", "linear model"))):
        for j, s in enumerate(("all",) + SEASONS):
            ax = axes[i, j]
            ends = []
            for v, lab, col in lines:
                g = seas[(seas["a"] == f"{fam}_{v}") & (seas["b"] == f"{fam}_own") &
                         (seas["season"] == s) & (seas["metric"] == "brier")].set_index("horizon").loc[hs]
                ax.fill_between(xs, 100 * g["skill_lo"], 100 * g["skill_hi"], color=col, alpha=0.12, lw=0)
                ax.plot(xs, 100 * g["skill"], color=col, marker="o", ms=5, mec="#fcfcfb", mew=1.2, label=lab)
                ends.append(100 * g["skill"].iloc[-1])
            ax.axhline(0, color=INK2, lw=0.8)
            ax.set_xticks(xs), ax.set_xticklabels(hs), ax.set_ylim(*ylim)
            ax.set_title(("all seasons" if s == "all" else s) + (f" · {famname}" if j == 0 else ""))
            if i == 1:
                ax.set_xlabel("horizon (h)")
            if j == 0:
                ax.set_ylabel("Brier gain over own-history\ncontrol (%)")
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.035))
    fig.suptitle(f"N4 — what information from other counties adds to a county's own history ({tag}; "
                 "bands: 95 % block-bootstrap)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(FIGURES / f"n4_gain_by_season_{split}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # 2. the regime-vs-raw-variables ladder at 6 h
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3), sharey=True)
    for ax, (fam, famname) in zip(axes, (("glm", "linear model"), ("hgb", "boosted trees"))):
        g = lad[lad["family"] == fam].set_index("variant").reindex(LADDER).dropna(subset=["brier"])
        y = np.arange(len(g))[::-1]
        ax.barh(y, g["brier"], height=0.55, color=CAT[0])
        for yy, v in zip(y, g["brier"]):
            ax.text(v + 0.0008, yy, f"{v:.4f}", va="center", fontsize=8, color=INK2)
        ax.set_yticks(y), ax.set_yticklabels([LADDER_TEXT[v] for v in g.index])
        ax.set_xlim(0, lad["brier"].max() * 1.12)
        ax.set_xlabel("Brier, 6 h (lower is better)"), ax.set_title(famname)
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Are regimes extra information, or the other variables compressed? ({tag}; "
                 "paired intervals for the differences are in the results table)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIGURES / f"ladder_{split}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # 3. horizon curves: skill over climatology
    sc = scores.set_index(["family", "variant", "horizon"])
    series = [("baseline", "persistence", "persistence", NEUTRAL),
              ("glm", "own", "linear, own history", CAT[0]), ("moe", "regime", "regime mixture of experts", CAT[1]),
              ("lowrank", "var", "low-rank (EOF + VAR)", CAT[2]), ("hgb", "own", "boosted, own history", CAT[3]),
              ("hgb", "both", "boosted, + local + global", CAT[4])]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    for ax, metric, ttl in ((axes[0], "brier", "Occurrence: Brier skill over climatology"),
                            (axes[1], "rmse", "Amount: squared-error skill over climatology")):
        ends, labs = [], []
        for fam, v, lab, col in series:
            if (fam, v, 6) not in sc.index:
                continue
            val = np.array([sc.loc[(fam, v, h), metric] for h in hs])
            ref = np.array([sc.loc[("baseline", "climatology", h), metric] for h in hs])
            skill = 1 - (val / ref if metric == "brier" else (val / ref) ** 2)
            ax.plot(xs, skill, color=col, marker="o", ms=5, mec="#fcfcfb", mew=1.2, label=lab)
            ends.append(skill[-1]), labs.append(lab)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(xs), ax.set_xticklabels(hs), ax.set_xlabel("horizon (h)")
        ax.set_title(ttl)
        lo = min(-0.05, np.nanmin([l.get_ydata().min() for l in ax.lines if len(l.get_ydata()) == len(hs)]))
        ax.set_ylim(max(lo, -0.6), None)
    axes[0].set_ylabel("skill (0 = climatology, 1 = perfect)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=6, fontsize=8, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(f"Skill by horizon ({tag})", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(FIGURES / f"horizon_skill_{split}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # 4. where the gain is: per-county relative Brier change at 6 h (boosted trees)
    own = evaluate("hgb", "own", 6, split)["county"]["brier"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.4))
    gains = {v: 100 * (1 - evaluate("hgb", v, 6, split)["county"]["brier"] / own) for v, _, _ in lines}
    vmax = max(float(np.abs(g).max()) for g in gains.values())
    for ax, (v, lab, _) in zip(axes, lines):
        sm = county_map(ax, gains[v], cmap=CMAP_DIV.reversed(), vmin=-vmax, vmax=vmax)
        ax.set_title(f"{lab}\nmedian {np.median(gains[v]):+.1f} %, "
                     f"better in {np.mean(gains[v] > 0):.0%} of counties", fontsize=9)
    cb = fig.colorbar(sm, ax=axes, shrink=0.75, pad=0.015)
    cb.set_label("Brier gain over own-history control (%) — blue = better")
    fig.suptitle(f"Where other counties help, 6 h, boosted trees ({tag})", fontsize=10, x=0.01, ha="left")
    fig.savefig(FIGURES / f"n4_gain_map_{split}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    log("figures written")


# ------------------------------------------------------------------ main

def main(split: str):
    present = models_present(split)
    core = [(fam, v, h) for fam in ("hgb", "glm") for v in ("own", "local", "global", "both")
            for h in data.HORIZONS]
    warm([(f, v, h, split, None) for f, v, h in present] +
         [(f, v, h, split, s) for f, v, h in core for s in SEASONS])
    scores = pd.DataFrame([score_row(f, v, h, split) for f, v, h in present])
    scores.to_csv(RESULTS / f"scores_{split}.csv", index=False)
    log(f"{len(scores)} models scored")
    f1, f3 = holm_family("family1_n4", split), holm_family("family3_linear", split)
    f2 = season_family(split)
    seas = by_season(split)
    lad = ladder(split)
    for name, df in (("family1_n4", f1), ("family2_season", f2), ("family3_linear", f3),
                     ("n4_by_season", seas), ("ladder", lad)):
        df.to_csv(RESULTS / f"{name}_{split}.csv", index=False)

    # a readable summary
    def wide(metric, fmt):
        t = scores.pivot_table(index=["family", "variant"], columns="horizon", values=metric)
        t = t.reset_index()
        t.columns = [str(c) if not isinstance(c, str) else c for c in t.columns]
        return md_table(t, fmt)

    def fam_table(df):
        t = df[["a", "b", "horizon", "metric", "value_a", "value_b", "diff", "ci_low", "ci_high",
                "p", "p_holm"]].copy()
        t["a"] = t["a"] + " − " + t["b"]
        return md_table(t.drop(columns="b").rename(columns={"a": "contrast"}), "{:.4f}")

    out = [f"# Role A results — {split}\n",
           "Per county, then averaged; intervals and p-values from the shared weekly block "
           "bootstrap; Holm within each pre-registered family.\n",
           "## Brier by horizon\n", wide("brier", "{:.4f}"),
           "\n## AUROC by horizon\n", wide("auroc", "{:.4f}"),
           "\n## AUPRC by horizon\n", wide("auprc", "{:.4f}"),
           "\n## RMSE (mm) by horizon\n", wide("rmse", "{:.3f}"),
           "\n## Family 1 — N4, boosted trees (a − b; negative = a better)\n", fam_table(f1),
           "\n## Family 2 — N4 season hypothesis (relative Brier gain, JJA − DJF)\n",
           md_table(f2, "{:.4f}"),
           "\n## Family 3 — regime and low-rank models vs the linear control\n", fam_table(f3),
           "\n## Regime-vs-raw-variables ladder, 6 h\n",
           md_table(lad[["family", "variant", "brier", "auroc", "auprc", "rmse", "vs", "d_brier",
                         "d_brier_lo", "d_brier_hi", "p_brier", "d_rmse", "p_rmse"]], "{:.4f}")]
    (RESULTS / f"RESULTS_{split}.md").write_text("\n".join(out) + "\n")
    figures(split, scores, seas, lad)


if __name__ == "__main__":
    if SPLIT == "rq4":
        print(rq4().round(4).to_string())
    else:
        main(SPLIT)
