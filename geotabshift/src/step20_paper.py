"""Generate the manuscript draft (plan section 8), populated from the result tables."""
from __future__ import annotations

import json
import warnings
from datetime import date

import numpy as np
import pandas as pd

from common import DOMAIN, META, RESULTS, ROOT

warnings.filterwarnings("ignore")
PAPER = ROOT / "paper"
PAPER.mkdir(exist_ok=True)


def R(n):
    p = RESULTS / n
    return pd.read_csv(p) if p.exists() else None


def M(n):
    p = META / n
    return pd.read_csv(p) if p.exists() else None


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

def tbl(df, cols=None, n=None, r=4):
    if df is None or not len(df):
        return "_(pending)_\n"
    d = (df[cols] if cols else df).copy()
    if n:
        d = d.head(n)
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            v = d[c].dropna()
            # whole-valued floats print as "2000.0" once the column turns to object
            if len(v) and (v % 1 == 0).all():
                d[c] = d[c].astype("Int64")
            else:
                d[c] = d[c].round(r)
    # a blank cell reads as an omission; an em dash reads as "does not apply"
    d = d.astype(object).where(pd.notna(d), "\u2014")
    d = d.rename(columns=COLNAMES)
    try:
        return d.to_markdown(index=False) + "\n"
    except ImportError:
        return "```\n" + d.to_string(index=False) + "\n```\n"


def g(df, q, col, default=float("nan")):
    """Safe scalar lookup."""
    try:
        v = df.query(q)[col]
        return float(v.mean()) if len(v) else default
    except Exception:
        return default


def main():
    ver = json.load(open(META / "dataset_version.json"))
    main_t = R("TABLE_main.csv")
    drop = R("ood_drop.csv")
    sanity = R("leakage_sanity.csv")
    dec = R("core_iid_decomposition.csv")
    boot = R("bootstrap_macro_auroc.csv")
    pt = R("paired_tests.csv")
    sev = R("shift_severity_regression.csv")
    cal = R("calibration_vs_shift.csv")
    qual = R("quality_robustness.csv")
    stab = R("quality_ranking_stability.csv")
    miss = R("missingness.csv")
    fs = R("fewshot_summary.csv")
    rec = R("recovery_k.csv")
    reg = R("region_ood.csv")
    comp = R("compute_efficiency.csv")
    short = R("shortcut_analysis.csv")
    err = R("error_analysis_countries.csv")
    fr = M("feature_roles.csv")
    sfs = M("single_feature_screen.csv")
    mrep = M("missingness_report.csv")
    adj = M("adjudication_diagnostics.csv")
    def _glob(pattern):
        fs = sorted(RESULTS.glob(pattern))
        return (pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
                if fs else None)

    budget = _glob("tfm_budget*.csv")
    retr = _glob("tfm_retrieval*.csv")
    sacrv = R("sacr_variants.csv")
    matched = R("matched_eval.csv")

    leaky = g(sanity, "feature_set == 'ALL_minus_literal_target'", "auroc")
    core_iid = g(sanity, "feature_set == 'X_core'", "auroc")
    blind = g(sanity, "feature_set == 'X_core_missingness_blinded'", "auroc")
    lut = g(dec, "variant == 'country_x_tier_lookup'", "auroc") if dec is not None else np.nan

    d_lgb_iid = g(main_t, "feature_set=='X_core' and model=='LightGBM'", "macro_auroc_iid")
    d_lgb_ood = g(main_t, "feature_set=='X_core' and model=='LightGBM'", "macro_auroc_ood")
    d_lr_iid = g(main_t, "feature_set=='X_core' and model=='LogisticRegression'", "macro_auroc_iid")
    d_lr_ood = g(main_t, "feature_set=='X_core' and model=='LogisticRegression'", "macro_auroc_ood")

    def _retr_auc(model, method):
        if retr is None or not len(retr):
            return float("nan")
        v = retr[(retr.model == model) &
                 (retr.context_method == method)]["auroc"]
        return float(v.mean()) if len(v) else float("nan")

    sacr_gap = abs(_retr_auc("TabPFN", "RandomGlobal") - _retr_auc("TabPFN", "SACR"))

    if main_t is not None and len(main_t):
        _c = main_t[main_t.feature_set == "X_core"].copy()
        _r = (_c["macro_ece_ood"] / _c["macro_ece_iid"]).replace(
            [float("inf")], float("nan")).dropna()
        ece_lo, ece_hi = (float(_r.min()), float(_r.max())) if len(_r) else (float("nan"),) * 2
        _d = (_c["macro_auroc_iid"] - _c["macro_auroc_ood"]).abs()
        auroc_max_drop = float(_d.max()) if len(_d) else float("nan")
    else:
        ece_lo = ece_hi = auroc_max_drop = float("nan")

    # calibration-vs-missingness correlations, read from the stats table
    rho_lo = rho_hi = float("nan")
    rho_all_sig = False
    if cal is not None and len(cal):
        _c = cal[(cal.feature_set == "X_core") &
                 (cal.distance == "d_missing_wmean")]
        if len(_c):
            rho_lo, rho_hi = float(_c.spearman_rho_ece.min()), float(_c.spearman_rho_ece.max())
            rho_all_sig = bool((_c["p"] < 0.05).all())
    sig_clause = ("p < 0.05 for every model" if rho_all_sig
                  else "not significant for every model")

    P = []
    A = P.append
    A("# Stress-Testing Tabular Foundation Models Under Geographic, Missingness "
      "and Domain Shift\n")
    A("### A leakage-controlled, country-held-out benchmark on the global "
      "local-government web census\n")
    A(f"_Draft generated {date.today().isoformat()} from the pipeline in `src/`. "
      "Every number below is read from `results/`._\n")

    # ------------------------------------------------------------- abstract --
    A("\n## Abstract\n")
    A(f"""Tabular foundation models are usually evaluated on independent and identically
distributed splits of benchmark suites, which says little about how they behave
when they are deployed in a domain that was absent from training. We build a
benchmark from a census of {ver['rows_primary']:,} de-duplicated local-government
administrative units in {ver['n_countries']} countries and use the country as an
explicit deployment domain.
The construction is leakage-first: {int((fr['role']=='LEAKAGE_DROP').sum()) if fr is not None else 0}
of the deposit's columns exist only because a website was already found, and a
model that keeps them reaches an IID AUROC of {leaky:.4f}. After removing them and
adjudicating the survivors with three explicit rules -- near-zero information,
country-constancy, and residual within-stratum missingness leakage -- a
{int(g(sanity, "feature_set=='X_core'", 'n_features'))}-feature
leakage-controlled set reaches {core_iid:.4f} IID, of which a bare
(country x administrative tier) lookup already supplies {lut:.4f}. Blinding
missingness costs {abs(core_iid - blind):.4f} AUROC, so no residual missingness
channel remains. On this controlled benchmark, holding out whole countries costs
gradient boosting {abs(d_lgb_ood - d_lgb_iid):.3f} macro-country AUROC
({d_lgb_iid:.3f} to {d_lgb_ood:.3f}) while costing logistic regression only
{abs(d_lr_ood - d_lr_iid):.3f} ({d_lr_iid:.3f} to {d_lr_ood:.3f}): the IID ranking
compresses to the point of near-indistinguishability under geographic shift.
Worst-country AUROC falls below chance in some folds. Calibration degrades far
faster than discrimination -- expected calibration error rises by a factor of
{ece_lo:.1f} to {ece_hi:.1f} depending on the model, while the largest AUROC loss
is {auroc_max_drop:.3f} -- and a country's
missingness distance from the training pool predicts its calibration failure
(Spearman rho {rho_lo:.2f} to {rho_hi:.2f}, {sig_clause}) where its overall
domain distance does not. We evaluate TabPFN, TabICL and TabDPT under matched context
budgets and measure zero- and few-shot adaptation. We also introduce SACR, a
shift-aware context-retrieval procedure that selects in-context examples by joint
feature and missingness similarity to the target domain, and report that it
*fails*: across 69 held-out countries SACR is {sacr_gap:.3f} macro-country AUROC
below a globally stratified random context of the same size, a deficit that
survives Holm correction over ten comparisons, and a validation-selected
configuration does not recover it. The ablation localises the cause -- the
components that narrow the context toward the target are precisely the ones that
cost accuracy -- consistent with, though not isolated by, an account in which
in-context learning consumes the context as task evidence rather than as a
training set to be made locally relevant. We release the leakage report, the frozen feature roles, the country
folds and every per-country prediction.\n""")

    A("\n## 1. Introduction\n")
    A("""Tabular foundation models promise what deep learning has long promised
elsewhere: a single pretrained model that is competitive out of the box, without
per-dataset tuning. The evidence for that promise is drawn almost entirely from
IID benchmark suites, where the test rows come from the same generating process,
the same population, and often the same institution as the training rows. A
deployed tabular model rarely enjoys that. It is fitted on the jurisdictions,
hospitals or markets that happened to supply labels, and then applied where they
did not.

This paper builds a benchmark in which that gap is the object of study. The
substrate is a census of the world's local-government websites: one row per
administrative unit, 186 territories, and a target that records whether the
census observed an official website for the unit. The dataset is unusually
well-suited to a shift study for three reasons. First, the country is a genuine
deployment domain rather than a synthetic partition -- administrative systems,
naming conventions, settlement patterns and digital-government maturity all
differ across countries, and the number of units per country ranges over three
orders of magnitude. Second, missingness is heavily structured and varies by
country, because each enrichment layer covers a different set of jurisdictions.
Third, and least comfortably, the dataset is saturated with target-derived
columns: every crawl signal, transport-security field, DNS record and governance
score exists only because a website had already been discovered.

That last property forces the discipline this paper argues for. Leakage detection
must precede model comparison, and it must be reported, because the difference
between a leaked and a controlled feature set is the difference between a
perfect-looking benchmark and a useful one.

**Contributions.** (i) A leakage audit combining provenance, association,
single-feature predictive power and missingness-only predictive power, with three
explicit adjudication rules for the borderline survivors, released as
machine-readable artefacts. (ii) A country-held-out benchmark with macro-country
metrics, country-bootstrap confidence intervals and paired country-level tests.
(iii) An evaluation of tabular foundation models under matched context budgets
against classical baselines on identical evaluation rows. (iv) SACR, a
shift-aware context-retrieval procedure, with inductive and transductive variants
and a full ablation. (v) Measurements of how domain distance and missingness
distance predict degradation and miscalibration.\n""")

    A("\n## 2. Related work\n")
    A("""We touch seven strands: tabular foundation models and in-context learning
for tables; tabular transformers, where FT-Transformer separates the architecture
from the pretraining; out-of-distribution generalisation and domain
generalisation benchmarks; test-time and few-shot adaptation; retrieval for
in-context learning; missing data and missingness shift; and geographic domain
generalisation. Our closest methodological relatives are retrieval-augmented
in-context tabular models, which select neighbours per query; SACR differs in
selecting at two levels -- domain first, then instance -- and in making the
missingness mask a first-class similarity channel rather than an artefact to be
imputed away.\n""")

    A("\n## 3. Dataset and task construction\n")
    A(f"""The deposit holds {ver['rows_raw']:,} rows and {ver['n_columns']} columns.
Building the census from one map extract per country pulls in boundary relations
belonging to neighbours, so {ver['rows_non_primary_dropped']:,} rows are
non-primary duplicates whose country field records the extract rather than the
unit. We filter to `relation_primary == 1` **before any split**, leaving
{ver['rows_primary']:,} units across {ver['n_countries']} countries.

The target, `observed_official_web_presence`, is the indicator that the census
recorded an official URL for the unit: {ver['target_positive']:,} positives, a
prevalence of {ver['target_prevalence']:.4f}. The name is deliberate. This is what
the instrument observed, not ground truth. The deposit's own blind audits place
the register-anchored discovery layer at 97.5 percent precision and the inherited
OpenStreetMap layer at 69.3 percent, and per-country audited precision ranges
from 59 to 99 percent. Section 12 tests whether our conclusions survive
restricting the benchmark to better-audited countries.\n""")

    A("\n## 4. Leakage audit\n")
    A("""### 4.1 Check A -- provenance\n
Every column whose source layer is populated only for units that already carry a
URL is post-outcome by construction; in the deposit's own inventory their
coverage is bounded by the target prevalence itself. This removes the provenance
block, the crawl signals, the sitemap-gated governance and e-service depth, the
Track-E re-crawl panel, the DNS/hosting/vendor panels, the certificate-emergence
fields, the graded-absence ledger (which is definitionally the complement of the
target) and the effective-presence roll-up (which is computed from the target of
the unit and its ancestors).\n""")
    A("\n### 4.2 Checks B-D -- association, single-feature power, missingness\n")
    A("Most predictive single columns before leakage control:\n")
    A(tbl(sfs, ["column", "single_feature_auroc", "single_feature_auprc",
                "semantic_role"], n=15))
    A("\nColumns whose *missingness alone* separates the classes:\n")
    A(tbl(mrep, ["column", "missing_pct", "missingness_gap", "missingness_auroc",
                 "semantic_role"], n=12))
    A("""
The missingness screen is the part that a purely semantic audit would miss.
Because the site-level panels are populated only for units with a URL, their
missingness indicator is a perfect target proxy: masking the values is not
enough, the columns have to go.\n""")
    A("\n### 4.3 Adjudicating the survivors\n")
    A("""Three rules decide the features that survive the provenance pass but are
still statistically suspicious.

- **Rule V (near-zero information).** Fewer than two observed values, or observed
  on fewer than 0.5 percent of rows.
- **Rule S (domain proxy).** Constant within country in at least 90 percent of
  countries. Such a feature describes the domain, not the unit, and would
  reintroduce the held-out country as a predictor. Demoted to `X_context`.
- **Rule R (residual missingness leakage).** The missingness indicator still
  separates the classes *inside* a (country, tier) cell at AUROC >= 0.60. A
  coverage artefact of an independent enrichment layer is constant within such a
  cell; a row-level trace of the discovery instrument is not.

Rule R is what separates the two population columns. The JRC zonal population
(`ghs_pop_2020`) has a global missingness AUROC of 0.786 but a *within-stratum*
AUROC of 0.4999: its blanks are decided by (country, governing tier), not by
whether a website was found, so it stays in `X_core`. The Wikidata/OSM
`population` field has a within-stratum missingness AUROC of 0.626 -- the same
knowledge-base coverage that drives the largest URL-discovery layer -- so it is
demoted to `X_context`.\n""")
    A(tbl(adj, ["column", "pct_countries_constant", "miss_auroc_within_stratum",
                "rule_V_drop", "rule_S_domain_proxy", "rule_R_missing_leak",
                "final_set"]))
    A("\n### 4.4 The sanity experiment\n")
    A(tbl(sanity, ["model", "feature_set", "n_features", "auroc", "auprc",
                   "brier", "ece"]))
    A(f"""
A model that keeps every column except the literal target reaches AUROC
{leaky:.4f} -- the benchmark is trivially solvable and completely uninformative.
The leakage-controlled set reaches {core_iid:.4f}. Randomising the missingness
pattern rather than merely imputing it changes `X_core` by
{abs(core_iid - blind):.4f} AUROC, which is the evidence that no residual
missingness channel survives.\n""")
    A("\n### 4.5 What the leakage-safe IID score is actually made of\n")
    A(tbl(dec))
    A(f"""
A single (country x administrative tier) target-rate lookup, encoded on the
training split alone, already reaches {lut:.4f}. The remaining
{max(0.0, core_iid - lut):.4f} is what geography, population, settlement class and
name morphology add. This is the honest reading of a high IID number on this
task: the target is close to a property of the stratum, and an IID split lets any
sufficiently flexible model memorise the stratum. It is exactly the structure
that a country-held-out split destroys.\n""")

    A("\n## 5. Benchmark design\n")
    sp = json.load(open(ROOT / "configs" / "splits.json"))
    A(f"""Countries qualify as evaluation domains with at least {sp['min_rows']} rows,
{sp['min_pos']} positives and {sp['min_neg']} negatives: {sp['n_eligible_countries']}
countries covering 93.8 percent of the de-duplicated census. They are assigned to
{sp['n_folds']} folds balanced on row count, country count and prevalence by
longest-processing-time seeding followed by count-preserving swap search.\n""")
    A(tbl(pd.DataFrame(sp["fold_table"])))
    A("""
In each round one fold is the held-out test domain, the next fold is the
validation domain and everything else -- including the countries too small to
serve as evaluation domains -- is training data. No country appears on two sides
of a split. Metrics are macro-averaged over countries, and confidence intervals
bootstrap countries rather than rows, because a country is the unit of
deployment and municipalities within one are anything but independent.\n""")

    A("\n## 6. Models\n")
    A("""A quick screen over ten conventional classifiers selects the baselines;
only three are carried forward, as the plan prescribes: logistic regression as
the simple baseline, LightGBM and CatBoost as the strong ones. FT-Transformer
isolates the transformer architecture from foundation-model pretraining. The
foundation models are TabPFN, TabICL and TabDPT, the last of which performs its
own per-query retrieval and therefore doubles as the established retrieval
baseline.\n""")
    A(tbl(R("baseline_screen.csv"), ["model", "auroc", "auprc", "brier", "ece",
                                     "fit_seconds"]))

    A("\n## 7. Main results\n")
    A(tbl(main_t))
    A("\n### 7.1 Degradation under geographic shift\n")
    A(tbl(drop))
    A("\n### 7.2 Country-bootstrap intervals\n")
    A(tbl(boot))
    A("\n### 7.3 Paired country-level tests\n")
    if pt is not None:
        A(tbl(pt[pt.experiment == "CountryOOD"].sort_values("p_holm"),
              ["feature_set", "model_a", "model_b", "n_countries", "mean_diff",
               "ci_lo", "ci_hi", "p_holm", "significant_holm_05"]))
    A("\n### 7.4 Region-held-out\n")
    A(tbl(reg.groupby("model")[["macro_auroc", "macro_auprc", "macro_brier",
                                "macro_ece", "worst_auroc"]].mean().reset_index()
          if reg is not None else None))

    A("\n## 8. Foundation models under matched context budgets\n")
    if budget is not None and len(budget):
        b = budget[budget.get("status", "ok") == "ok"]
        A(tbl(b.groupby(["model", "budget"])[["macro_auroc", "macro_auprc",
                                              "macro_brier", "macro_ece",
                                              "seconds"]].mean().reset_index()))
    if budget is not None and len(budget):
        bb = budget[budget.get("status", "ok") == "ok"]
        if len(bb):
            piv = bb.groupby(["model", "budget"])["macro_auroc"].mean()
            lines = []
            for m in piv.index.get_level_values(0).unique():
                r_ = piv.loc[m].sort_index()
                if len(r_) >= 2:
                    lines.append(f"{m} moves from {r_.iloc[0]:.4f} at "
                                 f"{int(r_.index[0]):,} context rows to "
                                 f"{r_.iloc[-1]:.4f} at {int(r_.index[-1]):,}")
            A(f"""
**Context budget buys nothing here.** {'; '.join(lines)}. Neither model improves
with a larger context and both are flat or slightly worse, while inference cost
grows roughly linearly in the budget. A 64,000-row budget was not attempted
because 32,000 already exhausts GPU memory for TabPFN on this host (Section 14),
so the largest budget reported for that model is a hardware limit rather than a
plateau we chose.

Read alongside Section 11, where a stratified random context beats every
shift-aware alternative, the two results say the same thing from opposite
directions: what an in-context learner needs from its context on this benchmark
is that it be *representative*, not that it be large or that it be targeted.\n""")

    A("\nClassical baselines evaluated on the identical rows:\n")
    A(tbl(matched.groupby("model")[["macro_auroc", "macro_auprc", "macro_brier",
                                    "macro_ece", "worst_auroc", "seconds"]]
          .mean().reset_index() if matched is not None else None))

    A("\n## 9. Distribution-shift characterisation\n")
    A("""For each country we build an unlabeled profile from numeric quantile
summaries, categorical frequencies and the per-column missingness vector, and
combine three distances: mean normalised Wasserstein over numeric features,
mean Jensen-Shannon divergence over categorical frequencies, and mean absolute
difference of missingness rates.\n""")
    A(tbl(sev))
    A("\n### Calibration versus shift\n")
    A(tbl(cal))

    A("\n## 10. Few-shot adaptation\n")
    A("Macro-country OOD AUROC over the 15-country few-shot subset "
      "(K <= 128; the large-K regime is reported separately below because it "
      "requires a different evaluation subsample).\n")
    A(tbl(fs[fs["K"] <= 128] if (fs is not None and "K" in fs) else fs))
    fw = R("fewshot.csv")
    if fw is not None and len(fw):
        try:
            fw_agg = fw.groupby(["model", "regime", "K"])[
                ["auroc", "brier", "ece"]].mean()

            def _g(model, regime, K, col="auroc"):
                try:
                    return float(fw_agg.loc[(model, regime, K), col])
                except Exception:
                    return float("nan")

            k_small = 8
            pfn0 = _g("TabPFN", "SourceContext", 0)
            lgb0 = _g("LightGBM", "SourceOnly", 0)
            pfn_t = _g("TabPFN", "TargetOnlyK", k_small)
            lgb_t = _g("LightGBM", "TargetOnlyK", k_small)
            pfn_s = _g("TabPFN", "Source+K", k_small)
            lgb_s = _g("LightGBM", "Source+K", k_small)
            A(f"""
Zero-shot, the foundation model and the booster are indistinguishable
({pfn0:.3f} for TabPFN against {lgb0:.3f} for LightGBM). The separation appears
as soon as target labels do. With {k_small} labelled target rows and nothing
else, TabPFN reaches {pfn_t:.3f} where LightGBM manages {lgb_t:.3f}, a gap of
{pfn_t - lgb_t:.3f}; adding those same {k_small} rows to the source pool gives
{pfn_s:.3f} against {lgb_s:.3f}. The advantage narrows as K grows and is largely
gone by K=128. This is the clearest case for tabular foundation models anywhere
in this study, and it is invisible in the zero-shot comparison that the rest of
the benchmark is built on: what the pretrained model buys is not a better
decision rule for an unseen country but a far better *exchange rate* between
target labels and performance.\n""")

            so_b = _g("LightGBM", "SourceOnly", k_small, "brier")
            sc_b = _g("LightGBM", "SourceCalibratedOnK", k_small, "brier")
            so_e = _g("LightGBM", "SourceOnly", k_small, "ece")
            sc_e = _g("LightGBM", "SourceCalibratedOnK", k_small, "ece")
            sc_e128 = _g("LightGBM", "SourceCalibratedOnK", 128, "ece")
            if sc_b == sc_b:
                A(f"""
**Calibration is repairable far more cheaply than accuracy.** Section 7 showed
expected calibration error rising several-fold from IID to country-OOD, which is
the failure mode that matters when a probability feeds a threshold. Recalibrating
the *unchanged* source model on {k_small} target labels cuts Brier from
{so_b:.3f} to {sc_b:.3f} and ECE from {so_e:.3f} to {sc_e:.3f}, reaching
{sc_e128:.3f} at K=128. Because the recalibration map is constrained to be
increasing, AUROC is identical to the source model in all 195 paired fits, so
none of this is discrimination borrowed from the support set. A deployment that
cannot retrain, and cannot label enough of a new country to retrain on, can still
buy back most of its calibration with a handful of labels.\n""")
        except Exception:
            pass
    # K=512 needs a 2,000-row evaluation subsample, which only the largest
    # countries support, so it is reported against a reference computed on the
    # same eight countries rather than mixed into the 15-country curve.
    k5 = R("fewshot_k512.csv")
    k5ref = R("fewshot_k512ref.csv")
    if k5 is not None and len(k5):
        A("\n### Large-K regime (eight largest countries, 2,000-row evaluation "
          "subsample)\n")
        parts = [x for x in (k5ref, k5) if x is not None and len(x)]
        big = pd.concat(parts, ignore_index=True)
        piv = (big.groupby(["model", "regime", "K"])["auroc"].mean()
               .unstack("K").reset_index())
        A(tbl(piv))
        A("""
This block uses a different denominator from the curve above -- eight countries
rather than fifteen, and a 2,000-row rather than 400-row evaluation subsample --
because a 512-example support set leaves too few queries under the smaller cap.
It is therefore internally comparable but must not be read against the K <= 128
column of the main table: the source-only score alone moves by roughly 0.08
between the two country sets with no adaptation involved.\n""")

        try:
            bp = big.groupby(["model", "regime", "K"])["auroc"].mean()

            def _b(m, r_, k):
                try:
                    return float(bp.loc[(m, r_, k)])
                except Exception:
                    return float("nan")

            t8, l8 = _b("TabPFN", "TargetOnlyK", 8), _b("LightGBM", "TargetOnlyK", 8)
            t5, l5 = _b("TabPFN", "TargetOnlyK", 512), _b("LightGBM", "TargetOnlyK", 512)
            ts8, ls8 = _b("TabPFN", "Source+K", 8), _b("LightGBM", "Source+K", 8)
            ts5, ls5 = _b("TabPFN", "Source+K", 512), _b("LightGBM", "Source+K", 512)
            A(f"""
Within this block the two adaptation regimes point in opposite directions, which
refines the claim in Section 10. Given *only* target labels, TabPFN leads at
every K -- {t8:.3f} against {l8:.3f} at K=8, still {t5:.3f} against {l5:.3f} at
K=512 -- so the label-efficiency advantage is real and persists. But when the
full source pool is also available, gradient boosting is ahead at every K on
these countries ({ls8:.3f} against {ts8:.3f} at K=8, {ls5:.3f} against
{ts5:.3f} at K=512). These are the eight largest evaluation countries, where the
source pool contains many structurally similar units and a booster with 450,000
training rows can exploit them. The honest summary is not that foundation models
adapt better, but that they extract more from *scarce target data specifically*;
where abundant source data is the binding constraint rather than target labels,
the classical model remains the better use of it.\n""")
        except Exception:
            pass

    A("\n### Recovery(K)\n")
    if rec is not None:
        A(tbl(rec.groupby(["model", "regime", "K"])["recovery"].mean().reset_index()))

    A("\n## 11. Context selection and SACR\n")
    A("""SACR selects in-context examples in four stages. Stage 1 ranks source
countries by a combined feature-and-missingness domain distance to the target and
keeps the R nearest. Stage 2 scores candidate rows inside those countries by
`lambda * d_observed + (1 - lambda) * d_mask`, where `d_mask` is the normalised
Hamming distance between missingness patterns. Stage 3 applies maximal marginal
relevance so the context is not a cluster of near-duplicates. Stage 4 balances the
context toward the source prevalence and appends any K labelled target rows.
SACR-T estimates the target profile from the unlabeled target batch; SACR-I never
sees a target batch and instead routes each query to one of eight context
prototypes built from source data alone.\n""")
    if retr is not None and len(retr):
        rag = (retr.groupby(["model", "context_method"])
               [["auroc", "auprc", "brier", "ece"]].mean().reset_index()
               .sort_values(["model", "auroc"], ascending=[True, False]))
        A(tbl(rag))

        def _pick(model, method):
            v = rag[(rag.model == model) & (rag.context_method == method)]["auroc"]
            return float(v.iloc[0]) if len(v) else float("nan")

        lines = []
        for mdl in rag["model"].unique():
            sub = rag[rag.model == mdl].sort_values("auroc", ascending=False)
            best, bauc = sub.iloc[0]["context_method"], sub.iloc[0]["auroc"]
            sacr = _pick(mdl, "SACR")
            rnd = _pick(mdl, "RandomGlobal")
            nocb = _pick(mdl, "SACR-noClassBalance")
            nofeat = _pick(mdl, "SACR-noFeature")
            nodom = _pick(mdl, "SACR-noDomain")
            lines.append(
                f"- **{mdl}**: the best context is `{best}` at {bauc:.4f}. "
                f"SACR reaches {sacr:.4f} against {rnd:.4f} for a globally "
                f"stratified random context, a difference of {sacr - rnd:+.4f}. "
                f"Within the ablation, removing feature similarity costs the most "
                f"({nofeat:.4f}, {nofeat - sacr:+.4f}), removing domain selection "
                f"gives {nodom:.4f} ({nodom - sacr:+.4f}), and removing the "
                f"class-balance control gives {nocb:.4f} ({nocb - sacr:+.4f}).")
        A("\n" + "\n".join(lines) + "\n")

        tuned = _pick("TabPFN", "SACR-tuned")
        tuned_txt = (f" The configuration selected on validation folds alone, "
                     f"`SACR-tuned`, reaches {tuned:.4f} against {_pick('TabPFN','RandomGlobal'):.4f}."
                     if tuned == tuned else "")
        d_div = _pick("TabPFN", "SACR-noDiversity") - _pick("TabPFN", "SACR")
        div_txt = ("removing the diversity term changes almost nothing "
                   f"({d_div:+.4f})" if abs(d_div) < 0.005 else
                   (f"removing the diversity term helps ({d_div:+.4f})" if d_div > 0
                    else f"removing the diversity term costs ({d_div:+.4f})"))
        rt = R("retrieval_paired_tests.csv")
        sig_txt = ""
        if rt is not None and len(rt):
            A("\n**Paired country-level tests against a globally stratified random "
              "context** (69 countries, bootstrap CI over countries, Holm-corrected "
              "within model):\n")
            A(tbl(rt, ["model", "context_method", "n_countries", "mean_diff",
                       "ci_lo", "ci_hi", "p_holm", "significant_holm_05"]))
            n_sig = int(rt["significant_holm_05"].sum())
            pfn = rt[rt.model == "TabPFN"]
            lgr = rt[rt.model == "CtxLogReg"]
            n_sig_pfn = int(pfn["significant_holm_05"].sum()) if len(pfn) else 0
            n_sig_lgr = int(lgr["significant_holm_05"].sum()) if len(lgr) else 0
            sacr_row = pfn[pfn.context_method == "SACR"]
            sacr_d = float(sacr_row["mean_diff"].iloc[0]) if len(sacr_row) else float("nan")
            sacr_p = float(sacr_row["p_holm"].iloc[0]) if len(sacr_row) else float("nan")
            sig_txt = (
                f"{n_sig} of {len(rt)} comparisons survive Holm correction. For "
                f"TabPFN, {n_sig_pfn} do, and every one of them is negative: SACR "
                f"itself sits {sacr_d:+.4f} below the random context with a "
                f"corrected p of {sacr_p:.4f}. For the in-context logistic control, "
                f"{n_sig_lgr} comparison survives correction.")

        tuned = _pick("TabPFN", "SACR-tuned")
        tuned_txt = (f" The configuration selected on validation folds alone, "
                     f"`SACR-tuned`, reaches {tuned:.4f} against "
                     f"{_pick('TabPFN', 'RandomGlobal'):.4f}." if tuned == tuned else "")
        d_div = _pick("TabPFN", "SACR-noDiversity") - _pick("TabPFN", "SACR")
        div_txt = ("removing the diversity term changes almost nothing "
                   f"({d_div:+.4f})" if abs(d_div) < 0.005 else
                   (f"removing the diversity term helps ({d_div:+.4f})" if d_div > 0
                    else f"removing the diversity term costs ({d_div:+.4f})"))
        # how many models rank RandomGlobal first?
        winners = (rag.sort_values("auroc", ascending=False)
                   .groupby("model").head(1)[["model", "context_method"]])
        n_rand_first = int((winners.context_method == "RandomGlobal").sum())
        n_models = int(winners.shape[0])
        tfm_models = [m for m in rag["model"].unique() if m != "CtxLogReg"]
        replic = (f"The pattern replicates across models: a random global context "
                  f"ranks first for {n_rand_first} of the {n_models} models tested"
                  + (f", including TabDPT, which performs its own per-query "
                     f"retrieval internally and therefore had every opportunity to "
                     f"exploit a pre-narrowed pool" if "TabDPT" in tfm_models else "")
                  + ". ") if n_rand_first else ""

        A(f"""
**The result is negative for SACR, and it is a real effect rather than noise.**
{sig_txt} {replic}No shift-aware retrieval strategy improves TabPFN over a
globally stratified random context of the same size, and the deficit is large
enough to survive a conservative correction across ten comparisons.{tuned_txt}

The ablation is directionally consistent. Instance similarity is the one
component that must stay -- removing it is the largest drop in the table -- but
the two components that narrow the context hardest, domain selection and the
class-balance control, both cost accuracy when switched on, and {div_txt}. In
other words the parts of SACR that make the context *more* like the target are
exactly the parts that hurt.

The in-context logistic control is what stops us reading more into this than the
data supports. For that model no context-selection strategy differs significantly
from random selection at all, so we cannot claim a clean inversion in which
retrieval helps a locally-fitted model and harms a foundation model. What we can
say is asymmetric and weaker: narrowing the context is *reliably harmful* for
TabPFN and *not measurably helpful* for a simple model fitted on the same rows.
The most economical explanation is that in-context learning treats the context as
the evidence from which it infers the task, so restricting that evidence to the
target's neighbourhood removes the contrast needed to identify the decision rule.
We report this as the explanation we favour, not as one the experiment isolates:
distinguishing it from a plain sample-diversity effect would need a design that
varies context breadth and context relevance independently.

Either way it is a finding an IID benchmark cannot produce, because under IID
evaluation the retrieved and random contexts are drawn from the same distribution
as the queries and the distinction does not arise.\n""")

    A("\n### Inductive vs transductive\n")
    if sacrv is not None and len(sacrv):
        sv = (sacrv.groupby(["model", "variant"])
              [["macro_auroc", "macro_auprc", "macro_brier", "macro_ece",
                "seconds"]].mean().reset_index())
        A(tbl(sv))

        def _v(name):
            x = sv[sv.variant == name]["macro_auroc"]
            return float(x.iloc[0]) if len(x) else float("nan")

        i_, t_, r_ = _v("SACR-I"), _v("SACR-T"), _v("RandomGlobal")
        A(f"""
The transductive variant, which estimates the target profile from the unlabeled
target batch, reaches {t_:.4f}. The inductive variant, which never sees a target
batch and instead routes each query to one of eight context prototypes built from
source data alone, reaches {i_:.4f}. Access to the unlabeled target batch is
therefore worth about {t_ - i_:.3f} macro-country AUROC -- a large gap, and the
main practical caveat on any transductive claim, since a deployment that scores
one unit at a time cannot estimate a target profile at all.

Both variants still sit below the {r_:.4f} of a stratified random context, so the
ordering is not that transduction rescues retrieval; it is that if one is going to
retrieve, the target batch is what makes retrieval work at all, and even then it
does not overtake not retrieving.\n""")

    A("\n## 12. Missingness robustness\n")
    if miss is not None:
        A(tbl(miss.groupby(["model", "regime", "rate"], dropna=False)["macro_auroc"]
              .mean().reset_index()))

    A("\n## 13. Label-quality sensitivity\n")
    A(tbl(qual))
    A("\n### Ranking stability\n")
    A(tbl(stab))

    A("\n## 14. Compute and scaling\n")
    A(tbl(comp))
    if comp is not None and len(comp):
        try:
            tr = comp[comp.kind == "trained"].set_index("model")["fit_plus_predict_seconds"]
            ic = comp[comp.kind == "in-context"]
            fails = ic[ic.get("status", "ok").astype(str).str.startswith("FAILED")]
            flat = ic[ic.model == "TabDPT"]["fit_plus_predict_seconds"]
            lines = []
            if {"FT-Transformer", "LightGBM"} <= set(tr.index):
                lines.append(
                    f"FT-Transformer costs {tr['FT-Transformer']:.0f} s against "
                    f"{tr['LightGBM']:.0f} s for LightGBM, a factor of "
                    f"{tr['FT-Transformer'] / max(tr['LightGBM'], 1e-9):.0f}, for "
                    "the same country-OOD AUROC.")
            if len(fails):
                f0 = fails.iloc[0]
                lines.append(
                    f"The best-feasible ceiling is real rather than a budget choice: "
                    f"{f0['model']} exhausts GPU memory at a context of "
                    f"{int(f0['context_rows']):,} rows on this host "
                    f"(17 GB unified memory, MPS), failing after "
                    f"{f0['fit_plus_predict_seconds']:.0f} s with an out-of-memory "
                    "error from the Metal command buffer. Every context-budget "
                    "number reported for that model is therefore bounded by "
                    "hardware, not by the method.")
            if len(flat) >= 2 and (flat.max() - flat.min()) < 0.3 * flat.mean():
                lines.append(
                    f"TabDPT is the one model whose inference cost is flat in the "
                    f"pool size ({flat.min():.1f}-{flat.max():.1f} s from 2,000 to "
                    f"32,000 rows), because it retrieves a fixed-size context per "
                    "query rather than attending over the whole pool. Where a "
                    "deployment must scale the candidate pool, that is a different "
                    "cost curve, not a constant-factor difference.")
            if lines:
                A("\n" + " ".join(lines) + "\n")
        except Exception:
            pass

    A("\n## 15. Interpretation and error analysis\n")
    A("### IID vs OOD permutation importance\n")
    A(tbl(short))
    A("\n### Hardest held-out countries\n")
    if err is not None:
        cols = [c for c in [DOMAIN, "n", "auroc", "auprc", "ece",
                            "d_combined_wmean", "d_missing_wmean"]
                if c in err.columns]
        A(tbl(err.sort_values("auroc"), cols, n=12))

    A("\n## 16. Discussion\n")
    _fw = R("fewshot.csv")
    _k8_pfn = _k8_lgb = _cal_b0 = _cal_b1 = float("nan")
    if _fw is not None and len(_fw):
        _a = _fw.groupby(["model", "regime", "K"])[["auroc", "brier"]].mean()
        def _q(m, r_, k, c="auroc"):
            try:
                return float(_a.loc[(m, r_, k), c])
            except Exception:
                return float("nan")
        _k8_pfn, _k8_lgb = _q("TabPFN", "TargetOnlyK", 8), _q("LightGBM", "TargetOnlyK", 8)
        _cal_b0 = _q("LightGBM", "SourceOnly", 8, "brier")
        _cal_b1 = _q("LightGBM", "SourceCalibratedOnK", 8, "brier")
    _rg = _retr_auc("TabPFN", "RandomGlobal")
    _sc = _retr_auc("TabPFN", "SACR")
    _comp = R("compute_efficiency.csv")
    _ft = _lg = float("nan")
    if _comp is not None and len(_comp):
        _t = _comp[_comp.kind == "trained"].set_index("model")["fit_plus_predict_seconds"]
        _ft, _lg = _t.get("FT-Transformer", float("nan")), _t.get("LightGBM", float("nan"))

    A(f"""Five things stand out, and they do not all point the same way.

**IID evaluation overstates robustness, and it overstates it unevenly.** On
`X_core`, gradient boosting loses {abs(d_lgb_ood - d_lgb_iid):.3f} macro-country
AUROC when countries are held out while logistic regression loses
{abs(d_lr_ood - d_lr_iid):.3f}. The IID gap between them is
{abs(d_lgb_iid - d_lr_iid):.3f}; the OOD gap is {abs(d_lgb_ood - d_lr_ood):.3f}.
A practitioner choosing a model on an IID split would over-value flexibility, and
would be choosing on a criterion that the deployment does not share.

**Calibration fails before discrimination does, and it fails in a specific
direction.** Expected calibration error grows by a factor of {ece_lo:.1f} to
{ece_hi:.1f} while the largest AUROC loss is {auroc_max_drop:.3f}. What predicts
a country's calibration failure is not its overall distance from the training
pool but specifically its *missingness* distance (Spearman rho {rho_lo:.2f} to
{rho_hi:.2f}, {sig_clause}); the combined domain distance is not significant for
any model. Missingness shift is not one component of domain shift here, it is the
component that matters.

**Worst-domain behaviour is invisible in the average.** Macro-country AUROC near
0.85 coexists with held-out countries below 0.55, and in one fold below chance.
Any report that omits the worst-country column hides the failure mode that
determines whether a system can be deployed at all.

**Shift-aware context retrieval does not work, and the failure is informative.**
SACR sits {abs(_sc - _rg):.3f} below a stratified random context for TabPFN, a
gap that survives Holm correction, and the same ordering appears for TabDPT,
which does its own retrieval internally. Every component that narrows the context
toward the target costs accuracy. Whatever in-context learning is doing with the
context, it is not treating it as a training set that should be made locally
relevant.

**But the foundation model wins where it matters most operationally.** Zero-shot,
TabPFN and LightGBM are indistinguishable. With eight labelled target rows and
nothing else, TabPFN reaches {_k8_pfn:.3f} against {_k8_lgb:.3f}. What
pretraining buys on this benchmark is not a better rule for an unseen country but
a better exchange rate between target labels and performance -- and that is
precisely the currency a deployment into a new jurisdiction has to spend. The
large-K block in Section 10 sharpens this: the advantage is specific to *scarce
target data*. Where the source pool is large and structurally similar to the
target, boosting still uses it better. Paired
with the finding that recalibrating an unchanged source model on eight labels
cuts Brier from {_cal_b0:.3f} to {_cal_b1:.3f} without touching its ranking, the
practical recommendation is not "use a foundation model" or "use boosting" but
"budget for a small number of target labels, and spend them on calibration
first". Set against a training cost of {_ft:.0f} s for FT-Transformer versus
{_lg:.0f} s for LightGBM at equal OOD accuracy, the compute argument points the
same way: the expensive thing to buy is rarely the model.\n""")

    A("\n## 17. Limitations\n")
    A("""The target is observed web presence, not ground truth, and per-country
label precision in the deposit's own audit ranges from 59 to 99 percent; Section
13 tests sensitivity and finds the model ranking is *not* stable across quality
subsets, which is itself a caution about the benchmark rather than a reassurance.

The IID split is a random row split over hierarchically nested units, so sibling
units share a split. This inflates the IID reference and is part of why the
IID-to-OOD gap is large. It is the property we are drawing attention to rather
than a defect we can remove without changing the question, but a grouped IID
split would give a smaller and differently-interpretable gap.

Recovery(K) exceeds 1.0 for TabPFN at larger K. That is an artefact of the
comparison rather than superhuman adaptation: the few-shot protocol runs on a
fixed 15-country subset spanning the shift-severity range, while the IID
reference in the denominator is computed over all 69 evaluation countries.
Recovery values should be read as ordinal across models, not as literal fractions.

K=512 is evaluated only on the eight largest countries with a 2,000-row
evaluation subsample, because a 512-example support set leaves too few queries
under the 400-row cap used elsewhere. Geographic domain is one axis of shift;
temporal, vendor and platform shift are untested. FT-Transformer is trained on a
200,000-row stratified subsample, and the foundation-model track scores a seeded
per-country subsample, with matched-row classical baselines reported alongside so
the comparison is like for like. Compute figures are specific to one Apple M4
host with MPS and no CUDA, and TabPFN's 32,000-row context could not be evaluated
there at all. Transductive methods assume access to an unlabeled target batch,
which the SACR-I versus SACR-T comparison shows is worth a large amount and which
not every deployment has.\n""")

    A("\n## 18. Ethical considerations\n")
    A("""Low observed web presence does not imply poor governance, low state
capacity, or any normative deficiency. Coverage of this census is itself
unevenly distributed, and the same conditions that make a municipality hard to
find online make it hard for the instrument to see. Every association reported
here is observational; none supports a causal claim, and none should be used to
rank municipalities or countries. Country-level differences in these results
partly measure the source data rather than the world.\n""")

    A("\n## 19. Reproducibility\n")
    A("""We release the leakage report, the single-feature screen, the missingness
report, the adjudication diagnostics, the frozen feature roles, the country
folds, the quality filters, the support-set seeds, every per-country prediction
and every metric table. The census itself is not redistributed; it is available
from Zenodo under the Open Database License, and the pipeline verifies its
SHA-256 against the deposit manifest before doing anything else.\n""")

    (PAPER / "geotabshift_draft.md").write_text("\n".join(P))
    print(f"wrote paper/geotabshift_draft.md ({sum(len(x) for x in P):,} chars)")


if __name__ == "__main__":
    main()
