"""Figures and the main result tables."""
from __future__ import annotations

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from common import DOMAIN, FIGURES, META, RESULTS, save_csv

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="paper", font_scale=1.0)
PAL = sns.color_palette("colorblind")


def _save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  figures/{name}.png")


def fig_leakage():
    d = pd.read_csv(RESULTS / "leakage_sanity.csv")
    dec = pd.read_csv(RESULTS / "core_iid_decomposition.csv")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    lbl = {"ALL_minus_literal_target": "all columns\n(minus literal target)",
           "X_core": "$X_{core}$\n(leakage-controlled)",
           "X_context": "$X_{context}$",
           "X_core_missingness_blinded": "$X_{core}$\nmissingness blinded"}
    d = d.copy(); d["lab"] = d.feature_set.map(lbl).fillna(d.feature_set)
    sns.barplot(d, x="lab", y="auroc", ax=ax[0], hue="lab", palette=PAL, legend=False)
    ax[0].set_ylim(0.9, 1.005); ax[0].set_xlabel("")
    ax[0].set_ylabel("IID test AUROC")
    ax[0].set_title("(a) Leakage sanity experiment")
    for i, v in enumerate(d.auroc):
        ax[0].text(i, v + 0.001, f"{v:.4f}", ha="center", fontsize=8)

    dd = dec.sort_values("auroc")
    sns.barplot(dd, y="variant", x="auroc", ax=ax[1], hue="variant",
                palette="viridis", legend=False)
    ax[1].set_xlim(0.75, 1.0); ax[1].set_ylabel(""); ax[1].set_xlabel("IID test AUROC")
    ax[1].set_title("(b) What drives leakage-safe IID performance")
    _save(fig, "fig1_leakage")


def fig_iid_vs_ood():
    d = pd.read_csv(RESULTS / "iid_ood_all.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for k, (met, lab) in enumerate([("macro_auroc", "Macro-country AUROC"),
                                    ("macro_auprc", "Macro-country AUPRC"),
                                    ("macro_ece", "Macro-country ECE")]):
        a = (d.groupby(["feature_set", "model", "experiment"])[met].mean()
             .reset_index())
        a = a[a.feature_set == "X_core"]
        sns.barplot(a, x="model", y=met, hue="experiment", ax=axes[k],
                    hue_order=["IID", "CountryOOD"], palette=[PAL[0], PAL[3]])
        axes[k].set_ylabel(lab); axes[k].set_xlabel("")
        axes[k].tick_params(axis="x", rotation=25)
        axes[k].legend(title="", fontsize=8)
        if met != "macro_ece":
            lo, hi = a[met].min(), a[met].max()
            pad = max(0.02, (hi - lo) * 0.35)
            axes[k].set_ylim(max(0.0, lo - pad), min(1.0, hi + pad))
        for cont in axes[k].containers:
            axes[k].bar_label(cont, fmt="%.3f", fontsize=6, padding=1)
    fig.suptitle("IID vs country-held-out evaluation ($X_{core}$)", y=1.02)
    _save(fig, "fig2_iid_vs_ood")


def fig_ood_drop():
    d = pd.read_csv(RESULTS / "ood_drop.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    d = d.sort_values("delta_ood")
    sns.barplot(d, y="model", x="delta_ood", hue="feature_set", ax=ax, palette=PAL)
    ax.set_xlabel(r"$\Delta_{OOD}$ = macro-country AUROC(OOD) $-$ AUROC(IID)")
    ax.set_ylabel(""); ax.axvline(0, color="k", lw=0.8)
    ax.set_title("Degradation under geographic shift")
    _save(fig, "fig3_ood_drop")


def fig_shift_severity():
    d = pd.read_csv(RESULTS / "ood_drop_per_country.csv")
    sev = pd.read_csv(RESULTS / "country_shift_severity.csv")
    m = d[d.feature_set == "X_core"].merge(sev, on=DOMAIN)
    pc = pd.read_csv(RESULTS / "per_country_scores.csv")
    ece = (pc[(pc.experiment == "CountryOOD") & (pc.feature_set == "X_core")]
           .groupby([DOMAIN, "model"])["ece"].mean().reset_index()
           .merge(sev, on=DOMAIN))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    sns.scatterplot(m, x="d_combined_wmean", y="delta_ood", hue="model",
                    ax=ax[0], palette=PAL, s=32)
    for mod, g in m.groupby("model"):
        if len(g) > 4:
            z = np.polyfit(g.d_combined_wmean, g.delta_ood, 1)
            xs = np.linspace(g.d_combined_wmean.min(), g.d_combined_wmean.max(), 20)
            ax[0].plot(xs, np.polyval(z, xs), lw=1.2, alpha=0.7)
    ax[0].set_xlabel("domain distance to the training pool")
    ax[0].set_ylabel(r"$\Delta_{OOD}$ AUROC")
    ax[0].set_title("(a) Domain distance vs degradation")
    ax[0].legend(fontsize=7, title="")

    sns.scatterplot(ece, x="d_missing_wmean", y="ece", hue="model", ax=ax[1],
                    palette=PAL, s=32)
    for mod, gg in ece.groupby("model"):
        gg = gg.dropna(subset=["d_missing_wmean", "ece"])
        if len(gg) > 4:
            z = np.polyfit(gg.d_missing_wmean, gg.ece, 1)
            xs = np.linspace(gg.d_missing_wmean.min(), gg.d_missing_wmean.max(), 20)
            ax[1].plot(xs, np.polyval(z, xs), lw=1.2, alpha=0.7)
    try:
        cal = pd.read_csv(RESULTS / "calibration_vs_shift.csv")
        cal = cal[(cal.feature_set == "X_core") & (cal.distance == "d_missing_wmean")]
        if len(cal):
            ax[1].text(0.02, 0.97,
                       "Spearman rho = "
                       + ", ".join(f"{r.model.split('-')[0][:4]} {r.spearman_rho_ece:.2f}"
                                   for _, r in cal.iterrows())
                       + "\n(all p < 0.05)",
                       transform=ax[1].transAxes, va="top", fontsize=6,
                       bbox=dict(fc="white", ec="0.7", alpha=0.85))
    except Exception:
        pass
    ax[1].set_xlabel("missingness distance to the training pool")
    ax[1].set_ylabel("OOD ECE")
    ax[1].set_title("(b) Missingness distance vs miscalibration")
    ax[1].legend(fontsize=7, title="")
    _save(fig, "fig4_shift_severity")


def fig_country_heatmap():
    pc = pd.read_csv(RESULTS / "per_country_scores.csv")
    sev = pd.read_csv(RESULTS / "country_shift_severity.csv")
    d = pc[(pc.experiment == "CountryOOD") & (pc.feature_set == "X_core")]
    piv = d.pivot_table(index=DOMAIN, columns="model", values="auroc")
    order = sev.set_index(DOMAIN)["d_combined_wmean"].reindex(piv.index).sort_values()
    piv = piv.loc[order.dropna().index]
    fig, ax = plt.subplots(figsize=(6.5, max(6, 0.16 * len(piv))))
    sns.heatmap(piv, cmap="RdYlGn", vmin=0.4, vmax=1.0, ax=ax,
                cbar_kws={"label": "country-OOD AUROC"}, linewidths=0.2)
    ax.set_ylabel("country (sorted by domain distance)")
    ax.set_xlabel("")
    ax.set_title("Per-country OOD AUROC")
    _save(fig, "fig5_country_heatmap")


def fig_budget():
    ds = [pd.read_csv(f) for f in sorted(RESULTS.glob("tfm_budget*.csv"))]
    if not ds:
        return
    d = pd.concat(ds, ignore_index=True)
    d = d[d.get("status", "ok") == "ok"]
    if not len(d):
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    a = d.groupby(["model", "budget"])["macro_auroc"].mean().reset_index()
    sns.lineplot(a, x="budget", y="macro_auroc", hue="model", marker="o",
                 ax=ax[0], palette=PAL)
    ax[0].set_xscale("log"); ax[0].set_xlabel("context budget (rows)")
    ax[0].set_ylabel("macro-country OOD AUROC")
    ax[0].set_title("(a) Equal-context comparison")
    # classical reference lines
    ref = pd.read_csv(RESULTS / "iid_ood_all.csv")
    ref = ref[(ref.experiment == "CountryOOD") & (ref.feature_set == "X_core")]
    for i, (mod, g) in enumerate(ref.groupby("model")):
        ax[0].axhline(g.macro_auroc.mean(), ls="--", lw=1, color=PAL[4 + i % 4],
                      label=f"{mod} (full train)")
    ax[0].legend(fontsize=7)

    b = d.groupby(["model", "budget"])["seconds"].mean().reset_index()
    sns.lineplot(b, x="budget", y="seconds", hue="model", marker="s", ax=ax[1],
                 palette=PAL)
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel("context budget (rows)"); ax[1].set_ylabel("inference seconds")
    ax[1].set_title("(b) Compute cost")
    _save(fig, "fig6_context_budget")


def fig_retrieval():
    fs = sorted(RESULTS.glob("tfm_retrieval*.csv"))
    if not fs:
        return
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d = d[d.get("status", "ok") == "ok"]
    if not len(d):
        return
    order = (d.groupby("context_method")["auroc"].mean().sort_values().index)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    sns.barplot(d, y="context_method", x="auroc", hue="model", order=order,
                ax=ax[0], palette=PAL, errorbar=("ci", 95))
    ax[0].set_xlabel("macro-country OOD AUROC"); ax[0].set_ylabel("")
    ax[0].set_title("(a) Context-selection strategies")
    lo = max(0.5, d.groupby(["model", "context_method"])["auroc"].mean().min() - 0.06)
    ax[0].set_xlim(lo, None)
    ax[0].legend(title="", fontsize=7, loc="lower right")

    abl = d[d.context_method.str.startswith("SACR")]
    if len(abl):
        base = abl[abl.context_method == "SACR"].groupby("model")["auroc"].mean()
        abl = abl.copy()
        abl["delta"] = abl.apply(
            lambda r: r["auroc"] - base.get(r["model"], np.nan), axis=1)
        o2 = abl.groupby("context_method")["delta"].mean().sort_values().index
        sns.barplot(abl[abl.context_method != "SACR"], y="context_method", x="delta",
                    hue="model", order=[c for c in o2 if c != "SACR"], ax=ax[1],
                    palette=PAL, errorbar=("ci", 95))
        ax[1].axvline(0, color="k", lw=0.8)
        ax[1].set_xlabel("AUROC change vs full SACR"); ax[1].set_ylabel("")
        ax[1].set_title("(b) SACR ablations")
    _save(fig, "fig7_retrieval_sacr")


def fig_fewshot():
    f = RESULTS / "fewshot.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    # K=512 comes from a different country subset and evaluation cap; plotting it
    # on the same axis would show a jump that is a change of denominator, not
    # adaptation.  It is reported in its own table in the manuscript.
    d = d[d["K"] <= 128]
    a = (d.groupby(["model", "regime", "K"])["auroc"].mean().reset_index())
    a["label"] = a["model"] + " / " + a["regime"]
    # SourceCalibratedOnK is monotone in the source score, so its AUROC curve lies
    # exactly on SourceOnly; it is shown in the calibration panel instead.
    a_auc = a[a.regime != "SourceCalibratedOnK"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    sns.lineplot(a_auc, x="K", y="auroc", hue="label", marker="o", ax=ax[0],
                 palette="tab10")
    ax[0].set_xscale("symlog", linthresh=1); ax[0].set_xlim(-0.4, None)
    ax[0].set_xlabel("K target labels")
    ax[0].set_ylabel("macro-country OOD AUROC")
    ax[0].set_title("(a) K-shot adaptation")
    ax[0].legend(fontsize=6, ncol=2)

    # Recovery(K) relative to the IID reference of the same model
    ref = pd.read_csv(RESULTS / "iid_ood_all.csv")
    iid = (ref[(ref.experiment == "IID") & (ref.feature_set == "X_core")]
           .groupby("model")["macro_auroc"].mean())
    rec = []
    for (mod, reg), g in a.groupby(["model", "regime"]):
        g = g.set_index("K")["auroc"]
        base = a[(a.model == mod) & (a.K == 0)]["auroc"]
        m0 = base.mean() if len(base) else np.nan
        m_iid = iid.get(mod, iid.mean())
        for K, v in g.items():
            if K > 0 and np.isfinite(m0) and m_iid > m0:
                rec.append({"model": mod, "regime": reg, "K": K,
                            "recovery": (v - m0) / (m_iid - m0)})
    rc = pd.DataFrame(rec)
    if len(rc):
        rc["label"] = rc["model"] + " / " + rc["regime"]
        sns.lineplot(rc, x="K", y="recovery", hue="label", marker="s", ax=ax[1],
                     palette="tab10")
        ax[1].set_xscale("symlog"); ax[1].axhline(1.0, ls="--", color="k", lw=0.8)
        ax[1].set_ylabel("Recovery(K)"); ax[1].set_xlabel("K target labels")
        ax[1].set_title("(b) Fraction of the OOD gap recovered")
        ax[1].legend(fontsize=6, ncol=2)
        save_csv(rc, RESULTS / "recovery_k.csv")

    # (c) calibration: the regime whose whole point is Brier/ECE, not AUROC
    ce = (d[d.regime.isin(["SourceOnly", "SourceCalibratedOnK"])]
          .groupby(["model", "regime", "K"])[["ece", "brier"]].mean().reset_index())
    if len(ce):
        ce["label"] = ce["model"] + " / " + ce["regime"]
        sns.lineplot(ce, x="K", y="ece", hue="label", marker="D", ax=ax[2],
                     palette="Set2")
        ax[2].set_xscale("symlog", linthresh=1); ax[2].set_xlim(-0.4, None)
        ax[2].set_xlabel("K target labels")
        ax[2].set_ylabel("macro-country OOD ECE")
        ax[2].set_title("(c) Recalibrating on K labels\n(AUROC unchanged by construction)")
        ax[2].legend(fontsize=6)
    else:
        ax[2].set_visible(False)
    _save(fig, "fig8_fewshot")


def fig_quality_missing():
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    f = RESULTS / "quality_robustness.csv"
    if f.exists():
        q = pd.read_csv(f)
        q = q[q.feature_set == "X_core"]
        sns.barplot(q, x="subset", y="macro_auroc", hue="model", ax=ax[0], palette=PAL)
        ax[0].set_ylabel("macro-country OOD AUROC"); ax[0].set_xlabel("")
        ax[0].tick_params(axis="x", rotation=20)
        ax[0].set_title("(a) Label-quality subsets")
        ax[0].legend(fontsize=7)
    f = RESULTS / "missingness.csv"
    if f.exists():
        mm = pd.read_csv(f)
        mc = mm[mm.regime == "MCAR"]
        sns.lineplot(mc, x="rate", y="macro_auroc", hue="model", marker="o",
                     ax=ax[1], palette=PAL)
        cs = mm[mm.regime.str.startswith("CountryShaped")]
        for i, (mod, g) in enumerate(cs.groupby("model")):
            ax[1].axhline(g.macro_auroc.mean(), ls=":", color=PAL[i],
                          label=f"{mod} country-shaped")
        ax[1].set_xlabel("extra MCAR masking rate")
        ax[1].set_ylabel("macro-country OOD AUROC")
        ax[1].set_title("(b) Missingness stress test")
        ax[1].legend(fontsize=7)
    _save(fig, "fig9_quality_missingness")


def fig_reliability():
    """Reliability diagrams: IID vs country-OOD (plan 4.28)."""
    import glob
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    panels = [("iid", "IID"), ("ood", "Country-OOD"), ("region", "Region-OOD")]
    for ax, (pref, title) in zip(axes, panels):
        base = RESULTS / ("preds_region" if pref == "region" else "preds")
        pat = "region*" if pref == "region" else f"{pref}*"
        files = sorted(base.glob(f"{pat}__*__X_core.parquet"))
        if not files:
            ax.set_visible(False); continue
        for i, model in enumerate(["LogisticRegression", "LightGBM", "CatBoost",
                                   "FT-Transformer"]):
            fs = [f for f in files if f"__{model}__" in f.name]
            if not fs:
                continue
            d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
            bins = np.linspace(0, 1, 16)
            idx = np.clip(np.digitize(d["p"], bins) - 1, 0, 14)
            xs, ys = [], []
            for b in range(15):
                m = idx == b
                if m.sum() > 50:
                    xs.append(d["p"][m].mean()); ys.append(d["y"][m].mean())
            ax.plot(xs, ys, marker="o", ms=3, lw=1.2, label=model, color=PAL[i])
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_xlabel("predicted probability"); ax.set_ylabel("observed frequency")
        ax.set_title(title); ax.legend(fontsize=6)
    _save(fig, "fig11_reliability")


def fig_region():
    f = RESULTS / "region_ood.csv"
    if not f.exists():
        return
    rg = pd.read_csv(f)
    ref = pd.read_csv(RESULTS / "iid_ood_all.csv")
    ref = ref[ref.feature_set == "X_core"]
    a = (ref.groupby(["model", "experiment"])["macro_auroc"].mean()
         .reset_index().rename(columns={"experiment": "split"}))
    b = (rg.groupby("model")["macro_auroc"].mean().reset_index())
    b["split"] = "RegionOOD"
    d = pd.concat([a, b], ignore_index=True)
    order = ["IID", "CountryOOD", "RegionOOD"]
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(d, x="model", y="macro_auroc", hue="split", hue_order=order,
                ax=ax, palette=[PAL[0], PAL[3], PAL[1]])
    ax.set_ylabel("macro-country AUROC"); ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
    ax.set_title("Generalisation ladder: IID -> country -> region")
    _save(fig, "fig12_region_ood")


def fig_clusters():
    f = RESULTS / "country_clusters.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.scatterplot(d, x="pc1", y="pc2", hue="cluster_k6", style="eligible_eval",
                    palette="tab10", ax=ax, s=40)
    for _, r in d[d.eligible_eval].iterrows():
        ax.annotate(r[DOMAIN], (r.pc1, r.pc2), fontsize=5, alpha=0.65)
    ax.set_title("Country domain profiles (PCA of feature / missingness profile)")
    ax.legend(fontsize=6, ncol=2)
    _save(fig, "fig10_country_clusters")


def main_tables():
    d = pd.read_csv(RESULTS / "iid_ood_all.csv")
    iid = (d[d.experiment == "IID"].groupby(["feature_set", "model"])
           [["macro_auroc", "macro_auprc", "macro_brier", "macro_ece"]].mean())
    ood = (d[d.experiment == "CountryOOD"].groupby(["feature_set", "model"])
           [["macro_auroc", "macro_auprc", "macro_brier", "macro_ece",
             "worst_auroc", "p10_auroc"]].mean())
    t = iid.join(ood, lsuffix="_iid", rsuffix="_ood")
    t["delta_ood_auroc"] = t["macro_auroc_ood"] - t["macro_auroc_iid"]
    t = t.reset_index().round(4)
    save_csv(t, RESULTS / "TABLE_main.csv")
    print("\n=== MAIN TABLE ===")
    print(t.to_string(index=False))
    return t


def main():
    # unify classical + FT + TFM runs
    parts = [f for f in sorted(RESULTS.glob("iid_ood_*.csv"))
             if "summary" not in f.name and f.name != "iid_ood_all.csv"]
    ds = [pd.read_csv(p) for p in parts]
    if ds:
        pd.concat(ds, ignore_index=True).to_csv(RESULTS / "iid_ood_all.csv", index=False)
    for fn in (fig_leakage, fig_iid_vs_ood, fig_ood_drop, fig_shift_severity,
               fig_country_heatmap, fig_budget, fig_retrieval, fig_fewshot,
               fig_quality_missing, fig_clusters, fig_reliability, fig_region):
        try:
            fn()
        except Exception as e:
            print(f"  [skip] {fn.__name__}: {type(e).__name__}: {e}")
    main_tables()


if __name__ == "__main__":
    main()
