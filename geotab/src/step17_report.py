"""Assemble the reproducibility package: README, environment spec and a results report."""
from __future__ import annotations

import json
import platform
import subprocess
import warnings
from datetime import date

import numpy as np
import pandas as pd

from common import DOMAIN, META, RESULTS, ROOT, save_csv

warnings.filterwarnings("ignore")


def R(name, **kw):
    p = RESULTS / name
    return pd.read_csv(p, **kw) if p.exists() else None


def M(name, **kw):
    p = META / name
    return pd.read_csv(p, **kw) if p.exists() else None


# Verbose generated column names overflow the text block once these tables are
# typeset; short headers keep every table inside the margin without shrinking
# the type until it is unreadable.
COLNAMES = {
    "macro_auroc": "AUROC", "macro_auprc": "AUPRC", "macro_brier": "Brier",
    "macro_ece": "ECE", "macro_logloss": "logloss", "macro_f1": "macroF1",
    "macro_balanced_accuracy": "balAcc",
    "macro_auroc_iid": "AUROC(IID)", "macro_auprc_iid": "AUPRC(IID)",
    "macro_brier_iid": "Brier(IID)", "macro_ece_iid": "ECE(IID)",
    "macro_auroc_ood": "AUROC(OOD)", "macro_auprc_ood": "AUPRC(OOD)",
    "macro_brier_ood": "Brier(OOD)", "macro_ece_ood": "ECE(OOD)",
    "delta_ood_auroc": "dAUROC", "delta_ood": "dAUROC",
    "relative_drop": "relDrop", "worst_auroc": "worst", "p10_auroc": "p10",
    "median_auroc": "median", "n_countries": "nCtry",
    "context_method": "context", "feature_set": "features",
    "fit_plus_predict_seconds": "sec", "fit_seconds": "sec",
    "peak_rss_gb": "RSS(GB)", "context_rows": "ctxRows", "train_rows": "trRows",
    "n_features": "nFeat", "test_rows": "nTest",
    "single_feature_auroc": "SF-AUROC", "single_feature_auprc": "SF-AUPRC",
    "observed_only_auroc": "obs-AUROC", "semantic_role": "role",
    "missingness_auroc": "missAUROC", "missingness_gap": "missGap",
    "missing_rate_target_0": "miss|y=0", "missing_rate_target_1": "miss|y=1",
    "missing_pct": "miss%", "pct_countries_constant": "%ctryConst",
    "miss_auroc_within_stratum": "missAUROC(strat)",
    "auroc_within_stratum": "AUROC(strat)",
    "rule_V_drop": "ruleV", "rule_S_domain_proxy": "ruleS",
    "rule_R_missing_leak": "ruleR", "final_set": "set",
    "spearman_rho_ece": "rho(ECE)", "spearman_rho": "rho",
    "robust_slope": "slope", "robust_slope_se": "slopeSE",
    "kendall_tau_vs_full": "tau", "spearman_vs_full": "rho",
    "significant_holm_05": "sig", "wilcoxon_p": "p", "p_holm": "pHolm",
    "mean_diff": "meanD", "median_diff": "medD",
    "requires_a_website_to_exist": "needsSite",
    "fit_plus_predict_sec": "sec", "n_prototypes": "nProto",
    "country_iso3": "country", "n_support": "nSup",
}

def fmt(df, cols=None, n=None, floatfmt=4):
    if df is None or not len(df):
        return "_(not available)_\n"
    d = df[cols] if cols else df
    if n:
        d = d.head(n)
    d = d.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            v = d[c].dropna()
            # whole-valued floats print as "2000.0" once the column turns to object
            if len(v) and (v % 1 == 0).all():
                d[c] = d[c].astype("Int64")
            else:
                d[c] = d[c].round(floatfmt)
    # a blank cell reads as an omission; an em dash reads as "does not apply"
    d = d.astype(object).where(pd.notna(d), "\u2014")
    d = d.rename(columns=COLNAMES)
    try:
        return d.to_markdown(index=False) + "\n"
    except ImportError:
        return "```\n" + d.to_string(index=False) + "\n```\n"


def main():
    ver = json.load(open(META / "dataset_version.json"))
    out = []
    A = out.append

    A(f"# GeoTabShift — Results Report\n")
    A(f"_Generated {date.today().isoformat()}_\n")
    A("## 1. Dataset and frozen version\n")
    A(fmt(pd.DataFrame([ver]).T.reset_index().rename(
        columns={"index": "field", 0: "value"})))

    A("\n## 2. Leakage audit\n")
    A("### 2.1 Role assignment\n")
    fr = M("feature_roles.csv")
    if fr is not None:
        A(fmt(fr["role"].value_counts().rename_axis("role")
              .reset_index(name="n_columns")))
    A("\n### 2.2 Most predictive single columns before leakage control\n")
    sf = M("single_feature_screen.csv")
    A(fmt(sf, ["column", "single_feature_auroc", "single_feature_auprc",
               "observed_only_auroc", "semantic_role"], n=20))
    A("\n### 2.3 Missingness leakage\n")
    mr = M("missingness_report.csv")
    A(fmt(mr, ["column", "missing_pct", "missing_rate_target_0",
               "missing_rate_target_1", "missingness_gap", "missingness_auroc",
               "semantic_role"], n=15))
    A("\n### 2.4 Adjudication of the surviving features\n")
    adj = M("adjudication_diagnostics.csv")
    A(fmt(adj, ["column", "pct_countries_constant", "miss_auroc_within_stratum",
                "auroc_within_stratum", "rule_V_drop", "rule_S_domain_proxy",
                "rule_R_missing_leak", "final_set"]))
    A("\n### 2.5 Leakage sanity experiment\n")
    A(fmt(R("leakage_sanity.csv"),
          ["model", "feature_set", "n_features", "auroc", "auprc", "brier", "ece"]))
    A("\n### 2.6 What actually drives leakage-safe IID performance\n")
    A(fmt(R("core_iid_decomposition.csv")))

    A("\n## 3. Benchmark design\n")
    sp = json.load(open(ROOT / "configs" / "splits.json"))
    A(f"- Country folds: {sp['n_folds']}; eligible evaluation countries: "
      f"{sp['n_eligible_countries']} (>= {sp['min_rows']} rows, >= {sp['min_pos']} "
      f"positives, >= {sp['min_neg']} negatives)\n")
    A(fmt(pd.DataFrame(sp["fold_table"])))
    A("\n### Label-quality subsets\n")
    qf = M("quality_filters.csv")
    if qf is not None:
        A(fmt(pd.DataFrame({
            "subset": ["Full (eligible)", "Quality80", "Quality90",
                       "HighConfidenceProvenance"],
            "n_countries": [int(qf.eligible_eval.sum()),
                            int(qf.Quality80.fillna(False).sum()),
                            int(qf.Quality90.fillna(False).sum()),
                            int(qf.HighConfidenceProvenance.fillna(False).sum())]})))

    A("\n## 4. Baseline screen (Phase C)\n")
    A(fmt(R("baseline_screen.csv")))

    A("\n## 5. Main result — IID vs country-held-out\n")
    A(fmt(R("TABLE_main.csv")))
    A("\n### OOD degradation\n")
    A(fmt(R("ood_drop.csv")))
    A("\n### Country-bootstrap 95% CIs on macro-country AUROC\n")
    A(fmt(R("bootstrap_macro_auroc.csv")))
    A("\n### Paired country-level tests (Wilcoxon, Holm-corrected)\n")
    pt = R("paired_tests.csv")
    if pt is not None:
        A(fmt(pt[pt.experiment == "CountryOOD"].sort_values("p_holm"),
              ["feature_set", "model_a", "model_b", "n_countries", "mean_diff",
               "ci_lo", "ci_hi", "p_holm", "significant_holm_05"]))

    A("\n## 6. Foundation models under equal context budgets\n")
    parts = [pd.read_csv(x) for x in sorted(RESULTS.glob("tfm_budget*.csv"))]
    if parts:
        b = pd.concat(parts, ignore_index=True)
        b = b[b.get("status", "ok") == "ok"]
        A(fmt(b.groupby(["model", "budget"])[
            ["macro_auroc", "macro_auprc", "macro_brier", "macro_ece", "seconds"]]
            .mean().reset_index()))
    A("\n### Matched-set classical baselines (identical evaluation rows)\n")
    me = R("matched_eval.csv")
    if me is not None:
        A(fmt(me.groupby("model")[["macro_auroc", "macro_auprc", "macro_brier",
                                   "macro_ece", "worst_auroc", "seconds"]]
              .mean().reset_index()))

    A("\n## 7. Context selection and SACR\n")
    parts = [pd.read_csv(x) for x in sorted(RESULTS.glob("tfm_retrieval*.csv"))]
    if parts:
        rr = pd.concat(parts, ignore_index=True)
        agg = (rr.groupby(["model", "context_method"])
               [["auroc", "auprc", "brier", "ece"]].mean().reset_index()
               .sort_values(["model", "auroc"], ascending=[True, False]))
        A(fmt(agg))

    A("\n## 8. Few-shot adaptation\n")
    fs = R("fewshot_summary.csv")
    A(fmt(fs))
    A("\n### Recovery(K)\n")
    rc = R("recovery_k.csv")
    if rc is not None:
        A(fmt(rc.groupby(["model", "regime", "K"])["recovery"].mean().reset_index()))

    A("\n## 9. Shift severity\n")
    A(fmt(R("shift_severity_regression.csv")))
    A("\n### Calibration vs shift\n")
    A(fmt(R("calibration_vs_shift.csv")))

    A("\n## 10. Missingness robustness\n")
    mm = R("missingness.csv")
    if mm is not None:
        A(fmt(mm.groupby(["model", "regime", "rate"], dropna=False)["macro_auroc"]
              .mean().reset_index()))

    A("\n## 11. Label-quality robustness\n")
    A(fmt(R("quality_robustness.csv")))
    A("\n### Ranking stability\n")
    A(fmt(R("quality_ranking_stability.csv")))

    A("\n## 12. Interpretation\n")
    A("### IID vs OOD permutation importance (shortcut analysis, $X_{core}$)\n")
    A(fmt(R("shortcut_analysis.csv")))
    A("\n### Hardest held-out countries\n")
    ea = R("error_analysis_countries.csv")
    if ea is not None:
        cols = [c for c in [DOMAIN, "n", "auroc", "auprc", "ece",
                            "d_combined_wmean", "d_missing_wmean", "cluster_k6"]
                if c in ea.columns]
        A(fmt(ea.sort_values("auroc"), cols, n=15))

    (ROOT / "RESULTS_REPORT.md").write_text("\n".join(out))
    print(f"wrote RESULTS_REPORT.md ({sum(len(x) for x in out)} chars)")

    # ------------------------------------------------------------ README -----
    readme = f"""# GeoTabShift

A leakage-controlled, country-held-out benchmark for tabular foundation models
under geographic and missingness distribution shift, built on
**{ver['name']}** (Zenodo record {ver['zenodo_record']}, version {ver['version']}).

## What this repository contains

| Path | Contents |
|---|---|
| `metadata/` | frozen dataset version, schema audit, leakage report, single-feature screen, missingness report, feature roles, country folds, quality filters |
| `configs/` | frozen `X_core` / `X_context` feature sets, split definition, shift weights |
| `src/` | the pipeline, one script per CRISP-DM stage |
| `results/` | per-country predictions, metric tables, statistical tests |
| `figures/` | paper figures |
| `RESULTS_REPORT.md` | the generated results report |
| `paper/GeoTabShift_CRISPDM_Report.pdf` | **the single consolidated report, organised by the six CRISP-DM phases** |
| `paper/*.pdf` | typeset manuscript, results report and leakage certificate |

## Dataset

The census is **not** redistributed here. Download it from
<https://zenodo.org/records/{ver['zenodo_record']}> into `data/raw/`:

```
local_web_census_merged.parquet   sha256 {ver['sha256'][:32]}...
quality_matrix.json
CODEBOOK.docx  USAGE_CAVEATS.docx  DEPOSIT_COLUMNS.docx  manifest.sha256.json
```

The census is released under the Open Database License; unit geometry and a large
share of the URLs derive from OpenStreetMap, so the ODbL attribution and
share-alike terms bind derived work.

## Reproducing

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
cd src

# --- Phase A/B: understand the data, then control leakage before modelling ---
python step01_data_audit.py           # freeze version, de-duplicate, schema audit
python step02_leakage_audit.py        # leakage checks A-D + missingness leakage
python step03_adjudicate.py           # rules V/S/R; freeze X_core and X_context
python step04_splits.py               # country folds, quality subsets, IID split
python step05_leakage_sanity.py       # leaky vs leakage-safe
python step05b_core_diagnostic.py     # decompose the leakage-safe IID score

# --- Phase C/D: baselines, then establish that geographic shift bites ---
python step06_baseline_screen.py      # conventional-classifier screen
python step07_iid_ood.py              # IID + country-held-out (run FT separately:
                                      #   --models FT-Transformer, own process)
python step19_region_ood.py           # region-held-out ladder
python step16_matched_eval.py         # classical baselines on the TFM eval rows

# --- Phase E/F: foundation models and shift characterisation ---
python step08_shift.py                # country profiles, distances, clusters
python step09_tfm_context.py --track budget    # equal-context comparison
python step18_compute.py --part classical      # compute table (two processes:
python step18_compute.py --part tfm            #   torch and LightGBM OpenMP clash)

# --- Phase G/H: adaptation and context selection ---
python step09c_tune_sacr.py           # SACR stage 1: tune R, lambda on val folds
python step09d_sacr_stage2.py         # stage 2: tune diversity/class-balance,
                                      #   then evaluate the frozen configuration
python step09_tfm_context.py --track retrieval # baselines + SACR ablations
python step09b_sacr_inductive.py      # SACR-I vs SACR-T
python step10_fewshot.py              # K-shot adaptation (K <= 128)
# large-K regime: a 512-row support set needs a 2,000-row evaluation subsample
python step10_fewshot.py --n-countries 8 --min-country-rows 3000 --eval-cap 2000 --ks 512 --out fewshot_k512
python step10_fewshot.py --n-countries 8 --min-country-rows 3000 --eval-cap 2000 --ks 8,32,128 --out fewshot_k512ref
python step10b_fix_calibration.py     # slope-constrained Platt recalibration

# --- Phase I/J/K/L: robustness, statistics, interpretation ---
python step11_missingness.py          # MCAR and country-shaped masking
python step12_quality.py              # label-quality robustness
python step13_stats.py                # bootstrap, paired tests, shift regressions
python step23_retrieval_stats.py      # paired tests for context strategies
python step14_interpretation.py       # IID vs OOD importance, error analysis

# --- Outputs ---
python step15_figures.py              # figures and the main tables
python step17_report.py               # RESULTS_REPORT.md, README, requirements
python step20_paper.py                # paper/geotabshift_draft.md
python step22_leakage_certificate.py  # LEAKAGE_AUDIT.md
python step21_coverage.py             # PLAN_COVERAGE.md
python step25_crispdm_report.py       # the consolidated CRISP-DM report
python step24_pdf.py                  # typeset PDFs (pandoc + xelatex)
```

Two ordering constraints are load-bearing. `step03` must run before any model is
fitted, because it is what freezes the feature sets. `step09c`/`step09d` must run
before the retrieval track, because they select SACR's hyper-parameters on
validation-fold countries and the test folds must stay unseen.

FT-Transformer and the gradient-boosting libraries each load their own OpenMP
runtime; running them in one process deadlocks on this platform, so `step07`
is invoked once per model family and `step18` is split into two parts.

## Key design decisions

1. **De-duplication before anything keyed on country.** The deposit contains
   {ver['rows_non_primary_dropped']:,} non-primary duplicate rows whose `country_iso3`
   is the country of the map extract rather than of the unit. All work uses
   `relation_primary == 1` ({ver['rows_primary']:,} rows, {ver['n_countries']} countries).

2. **Leakage control precedes modelling.** Every column whose source layer is
   populated only for units that already carry a URL is removed. A naive model
   that keeps them reaches AUROC 1.0000.

3. **Three adjudication rules** decide the borderline survivors: near-zero
   information (rule V), country-constancy (rule S, a domain proxy), and residual
   within-(country, tier) missingness leakage (rule R).

4. **Countries are the evaluation units.** Metrics are macro-averaged over
   countries and confidence intervals bootstrap countries, not rows.

## Limitations

- The target is *observed* official web presence, not ground truth. Country-level
  label precision varies from 59% to 99% in the deposit's own audit; the
  `Quality80` / `Quality90` subsets test sensitivity to this.
- Geographic domain is one kind of shift; temporal and vendor shift are not tested.
- Compute comparisons are hardware-specific
  ({platform.processor() or platform.machine()}, MPS, no CUDA).
- FT-Transformer is trained on a 200,000-row stratified subsample and the
  foundation-model track scores a seeded per-country subsample; `step16` provides
  matched-row classical baselines for a like-for-like comparison.

## Ethics

Low observed web presence does not imply poor governance. All associations here
are observational; nothing in this repository supports a causal or normative
ranking of municipalities or countries.
"""
    (ROOT / "README.md").write_text(readme)
    print("wrote README.md")

    freeze = ""
    for cmd in (["uv", "pip", "freeze"], ["python", "-m", "pip", "freeze"]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if r.returncode == 0 and r.stdout.strip():
                freeze = r.stdout
                break
        except Exception:
            continue
    if not freeze:
        import importlib.metadata as md
        freeze = "\n".join(sorted(f"{d.metadata['Name']}=={d.version}"
                                   for d in md.distributions()
                                   if d.metadata.get("Name"))) + "\n"
    (ROOT / "requirements.txt").write_text(freeze)
    print(f"wrote requirements.txt ({len(freeze.splitlines())} packages)")


if __name__ == "__main__":
    main()
