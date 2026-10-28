"""Phase K - country bootstrap, paired tests with Holm correction, calibration,
and the shift-severity regressions (plan 4.12, 5.7, 5.8, 4.28)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from statsmodels.robust.robust_linear_model import RLM
import statsmodels.api as sm

from common import DOMAIN, META, RESULTS, SEED, save_csv, save_json
from modeling import per_country

warnings.filterwarnings("ignore")
PRED = RESULTS / "preds"
N_BOOT = 10_000


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, (m - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def load_country_scores():
    rows = []
    for f in sorted(PRED.glob("*.parquet")):
        parts = f.stem.split("__")
        if len(parts) != 3:
            continue
        exp, model, fset = parts
        d = pd.read_parquet(f)
        pc = per_country(d["y"].values, d["p"].values, d[DOMAIN].astype(str).values)
        pc["experiment"] = "IID" if exp.startswith("iid") else "CountryOOD"
        pc["model"] = model
        pc["feature_set"] = fset
        rows.append(pc)
    return pd.concat(rows, ignore_index=True)


def main():
    cs = load_country_scores()
    save_csv(cs, RESULTS / "per_country_scores.csv")
    cf = pd.read_csv(META / "country_folds.csv")
    eligible = set(cf.loc[cf.eligible_eval, DOMAIN])
    cs = cs[cs[DOMAIN].isin(eligible)]
    print(f"per-country scores: {len(cs)} rows, "
          f"{cs.model.nunique()} models, {cs[DOMAIN].nunique()} countries")

    # ---------------------------------------------------- country bootstrap --
    print("\n[1] country bootstrap of macro-country AUROC")
    rng = np.random.default_rng(SEED)
    boot = []
    for (exp, fset, model), sub in cs.groupby(["experiment", "feature_set", "model"]):
        s = sub.dropna(subset=["auroc"])
        cs_list = s[DOMAIN].unique()
        if len(cs_list) < 5:
            continue
        by_c = s.groupby(DOMAIN)["auroc"].mean()
        vals = by_c.values
        idx = rng.integers(0, len(vals), size=(N_BOOT, len(vals)))
        reps = vals[idx].mean(1)
        boot.append({"experiment": exp, "feature_set": fset, "model": model,
                     "macro_auroc": float(vals.mean()),
                     "ci_lo": float(np.percentile(reps, 2.5)),
                     "ci_hi": float(np.percentile(reps, 97.5)),
                     "n_countries": len(vals)})
    bt = pd.DataFrame(boot)
    save_csv(bt, RESULTS / "bootstrap_macro_auroc.csv")
    print(bt.sort_values(["experiment", "feature_set", "macro_auroc"],
                         ascending=[True, True, False]).to_string(index=False))

    # ------------------------------------------------------- paired tests ----
    print("\n[2] paired country-level tests (Wilcoxon, Holm-corrected)")
    tests = []
    for (exp, fset), sub in cs.groupby(["experiment", "feature_set"]):
        piv = sub.pivot_table(index=DOMAIN, columns="model", values="auroc")
        models = list(piv.columns)
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                a, b = models[i], models[j]
                d = piv[[a, b]].dropna()
                if len(d) < 8:
                    continue
                diff = d[a] - d[b]
                try:
                    st, p = wilcoxon(d[a], d[b])
                except ValueError:
                    continue
                reps = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
                bd = diff.values[reps].mean(1)
                tests.append({"experiment": exp, "feature_set": fset,
                              "model_a": a, "model_b": b, "n_countries": len(d),
                              "mean_diff": float(diff.mean()),
                              "median_diff": float(diff.median()),
                              "ci_lo": float(np.percentile(bd, 2.5)),
                              "ci_hi": float(np.percentile(bd, 97.5)),
                              "wilcoxon_p": float(p)})
    tt = pd.DataFrame(tests)
    if len(tt):
        for (exp, fset), g in tt.groupby(["experiment", "feature_set"]):
            tt.loc[g.index, "p_holm"] = holm(g["wilcoxon_p"].values)
        tt["significant_holm_05"] = tt["p_holm"] < 0.05
        save_csv(tt, RESULTS / "paired_tests.csv")
        print(tt[tt.experiment == "CountryOOD"].sort_values("p_holm")
              .to_string(index=False))

    # ------------------------------------------------------- OOD drop --------
    print("\n[3] IID -> OOD degradation")
    m = (cs.groupby(["experiment", "feature_set", "model", DOMAIN])["auroc"]
         .mean().reset_index())
    piv = m.pivot_table(index=["feature_set", "model", DOMAIN],
                        columns="experiment", values="auroc").reset_index()
    piv = piv.dropna(subset=["IID", "CountryOOD"])
    piv["delta_ood"] = piv["CountryOOD"] - piv["IID"]
    piv["relative_drop"] = piv["delta_ood"] / piv["IID"]
    save_csv(piv, RESULTS / "ood_drop_per_country.csv")
    agg = (piv.groupby(["feature_set", "model"])
           [["IID", "CountryOOD", "delta_ood", "relative_drop"]].mean().reset_index())
    save_csv(agg, RESULTS / "ood_drop.csv")
    print(agg.to_string(index=False))

    # -------------------------------------------- shift severity regression --
    print("\n[4] shift severity vs OOD degradation")
    sev = pd.read_csv(RESULTS / "country_shift_severity.csv")
    ood = piv[piv.feature_set == "X_core"].merge(sev, on=DOMAIN, how="inner")
    out = []
    for model, g in ood.groupby("model"):
        for dcol in ["d_combined_wmean", "d_numeric_wmean", "d_missing_wmean",
                     "d_categorical_wmean", "d_combined_min"]:
            g2 = g.dropna(subset=[dcol, "delta_ood"])
            if len(g2) < 10:
                continue
            rho, p = spearmanr(g2[dcol], g2["delta_ood"])
            X = sm.add_constant(g2[[dcol]].values)
            rl = RLM(g2["delta_ood"].values, X).fit()
            out.append({"model": model, "distance": dcol, "n": len(g2),
                        "spearman_rho": rho, "spearman_p": p,
                        "robust_slope": float(rl.params[1]),
                        "robust_slope_se": float(rl.bse[1])})
        # calibration degradation vs missingness distance
        g3 = g.dropna(subset=["d_missing_wmean"])
    sr = pd.DataFrame(out)
    save_csv(sr, RESULTS / "shift_severity_regression.csv")
    print(sr.to_string(index=False))

    # ---- calibration: does ECE degrade with missingness distance? -----------
    ece = (cs[cs.experiment == "CountryOOD"]
           .groupby(["feature_set", "model", DOMAIN])[["ece", "brier"]]
           .mean().reset_index().merge(sev, on=DOMAIN))
    cal = []
    for (fs, model), g in ece.groupby(["feature_set", "model"]):
        for dcol in ["d_missing_wmean", "d_combined_wmean"]:
            g2 = g.dropna(subset=[dcol, "ece"])
            if len(g2) < 10:
                continue
            rho, p = spearmanr(g2[dcol], g2["ece"])
            cal.append({"feature_set": fs, "model": model, "distance": dcol,
                        "spearman_rho_ece": rho, "p": p, "n": len(g2)})
    cc = pd.DataFrame(cal)
    save_csv(cc, RESULTS / "calibration_vs_shift.csv")
    print("\n[5] calibration degradation vs shift")
    print(cc.to_string(index=False))


if __name__ == "__main__":
    main()
