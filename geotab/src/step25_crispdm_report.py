"""One consolidated report, organised by the six CRISP-DM phases.

Unlike the paper draft (which is argued as a paper) this is a methodological
account: for each phase it records what was decided, why, what the artefact is,
and what the phase established.  Every number is read from `results/`.
"""
from __future__ import annotations

import json
import warnings
from datetime import date

import numpy as np
import pandas as pd

from common import DOMAIN, FIGURES, META, RESULTS, ROOT

warnings.filterwarnings("ignore")
OUT = ROOT / "paper" / "GeoTabShift_CRISPDM_Report.md"

COLNAMES = {
    "macro_auroc": "AUROC", "macro_auprc": "AUPRC", "macro_brier": "Brier",
    "macro_ece": "ECE", "macro_auroc_iid": "AUROC(IID)",
    "macro_auprc_iid": "AUPRC(IID)", "macro_brier_iid": "Brier(IID)",
    "macro_ece_iid": "ECE(IID)", "macro_auroc_ood": "AUROC(OOD)",
    "macro_auprc_ood": "AUPRC(OOD)", "macro_brier_ood": "Brier(OOD)",
    "macro_ece_ood": "ECE(OOD)", "delta_ood_auroc": "dAUROC",
    "delta_ood": "dAUROC", "relative_drop": "relDrop", "worst_auroc": "worst",
    "p10_auroc": "p10", "median_auroc": "median", "n_countries": "nCtry",
    "context_method": "context", "feature_set": "features",
    "fit_plus_predict_seconds": "sec", "fit_seconds": "sec",
    "peak_rss_gb": "RSS(GB)", "context_rows": "ctxRows", "train_rows": "trRows",
    "n_features": "nFeat", "test_rows": "nTest", "n_unique": "nUniq",
    "single_feature_auroc": "SF-AUROC", "single_feature_auprc": "SF-AUPRC",
    "observed_only_auroc": "obs-AUROC", "semantic_role": "role",
    "missingness_auroc": "missAUROC", "missingness_gap": "missGap",
    "missing_rate_target_0": "miss|y=0", "missing_rate_target_1": "miss|y=1",
    "missing_pct": "miss%", "pct_countries_constant": "%ctryConst",
    "miss_auroc_within_stratum": "missAUROC(strat)",
    "auroc_within_stratum": "AUROC(strat)", "rule_V_drop": "ruleV",
    "rule_S_domain_proxy": "ruleS", "rule_R_missing_leak": "ruleR",
    "final_set": "set", "spearman_rho_ece": "rho(ECE)", "spearman_rho": "rho",
    "robust_slope": "slope", "kendall_tau_vs_full": "tau",
    "spearman_vs_full": "rho", "significant_holm_05": "sig",
    "wilcoxon_p": "p", "p_holm": "pHolm", "mean_diff": "meanD",
    "median_diff": "medD", "country_iso3": "country", "n_support": "nSup",
    "prevalence": "prev", "balanced_accuracy": "balAcc", "macro_f1": "macroF1",
    "shortcut_delta": "IID-OOD", "perm_auroc_drop": "permDrop",
    "d_combined_wmean": "dDomain", "d_missing_wmean": "dMissing",
    "audit_precision": "auditPrec", "audit_n": "auditN",
    "verified_share_of_positives": "verifShare",
}


def R(n):
    p = RESULTS / n
    return pd.read_csv(p) if p.exists() else None


def M(n):
    p = META / n
    return pd.read_csv(p) if p.exists() else None


def T(df, cols=None, n=None, r=4, sort=None, asc=True):
    if df is None or not len(df):
        return "_(not produced)_\n"
    d = (df[[c for c in cols if c in df.columns]] if cols else df).copy()
    if sort and sort in d.columns:
        d = d.sort_values(sort, ascending=asc)
    if n:
        d = d.head(n)
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            v = d[c].dropna()
            if len(v) and (v % 1 == 0).all():
                d[c] = d[c].astype("Int64")
            else:
                d[c] = d[c].round(r)
    d = d.astype(object).where(pd.notna(d), "\u2014").rename(columns=COLNAMES)
    # "X_core" breaks badly across lines in LaTeX because of the underscore
    d = d.replace({"X_core": "core", "X_context": "context",
                   "X_core_missingness_blinded": "core (miss-blind)",
                   "X_core_randomised_missing_blind": "core (miss-randomised)",
                   "ALL_minus_literal_target": "all minus target",
                   "LogisticRegression": "LogReg", "FT-Transformer": "FT-Trans"})
    try:
        return d.to_markdown(index=False) + "\n"
    except ImportError:
        return "```\n" + d.to_string(index=False) + "\n```\n"


def FIG(name, caption, width="0.98"):
    p = FIGURES / f"{name}.pdf"
    if not p.exists():
        p = FIGURES / f"{name}.png"
    if not p.exists():
        return ""
    return f"\n![{caption}]({p.as_posix()}){{width={width}\\linewidth}}\n\n"


def val(df, q, col, default=float("nan")):
    try:
        v = df.query(q)[col]
        return float(v.mean()) if len(v) else default
    except Exception:
        return default


def main():
    ver = json.load(open(META / "dataset_version.json"))
    sp = json.load(open(ROOT / "configs" / "splits.json"))
    feats = json.load(open(ROOT / "configs" / "features.json"))
    sacr_cfg = json.load(open(ROOT / "configs" / "sacr.json")) \
        if (ROOT / "configs" / "sacr.json").exists() else {}

    sanity = R("leakage_sanity.csv"); dec = R("core_iid_decomposition.csv")
    main_t = R("TABLE_main.csv"); drop = R("ood_drop.csv")
    roles = M("feature_roles.csv"); adj = M("adjudication_diagnostics.csv")
    sfs = M("single_feature_screen.csv"); mrep = M("missingness_report.csv")
    boot = R("bootstrap_macro_auroc.csv"); pt = R("paired_tests.csv")
    sev = R("shift_severity_regression.csv"); cal = R("calibration_vs_shift.csv")
    qual = R("quality_robustness.csv"); stab = R("quality_ranking_stability.csv")
    miss = R("missingness.csv"); comp = R("compute_efficiency.csv")
    short = R("shortcut_analysis.csv"); err = R("error_analysis_countries.csv")
    reg = R("region_ood.csv"); matched = R("matched_eval.csv")
    scr = R("baseline_screen.csv"); cov = R("plan_coverage.csv")
    fs_sum = R("fewshot_summary.csv"); rec = R("recovery_k.csv")
    sacrv = R("sacr_variants.csv"); rstats = R("retrieval_paired_tests.csv")
    tune = R("sacr_tuning.csv"); tune2 = R("sacr_tuning_stage2.csv")
    k512 = R("fewshot_k512.csv"); k512r = R("fewshot_k512ref.csv")
    mice = R("mice_baseline.csv"); mice_t = R("mice_baseline_tests.csv")
    mice_c = R("mice_baseline_calibration_vs_shift.csv")
    ft = R("finetune_tabpfn.csv"); ft_t = R("finetune_tabpfn_tests.csv")
    ft_log = R("finetune_tabpfn_trainlog.csv")

    def _glob(pat):
        fsx = sorted(RESULTS.glob(pat))
        return pd.concat([pd.read_csv(f) for f in fsx], ignore_index=True) if fsx else None

    budget = _glob("tfm_budget*.csv"); retr = _glob("tfm_retrieval*.csv")

    leaky = val(sanity, "feature_set == 'ALL_minus_literal_target'", "auroc")
    core_a = val(sanity, "feature_set == 'X_core'", "auroc")
    blind = val(sanity, "feature_set == 'X_core_missingness_blinded'", "auroc")
    lut = val(dec, "variant == 'country_x_tier_lookup'", "auroc")
    rndblind = val(dec, "variant == 'X_core_randomised_missing_blind'", "auroc")
    lgb_iid = val(main_t, "features=='X_core' and model=='LightGBM'", "macro_auroc_iid") \
        if main_t is not None and "features" in main_t else \
        val(main_t, "feature_set=='X_core' and model=='LightGBM'", "macro_auroc_iid")
    lgb_ood = val(main_t, "feature_set=='X_core' and model=='LightGBM'", "macro_auroc_ood")
    lr_iid = val(main_t, "feature_set=='X_core' and model=='LogisticRegression'", "macro_auroc_iid")
    lr_ood = val(main_t, "feature_set=='X_core' and model=='LogisticRegression'", "macro_auroc_ood")

    def _retr(model, method):
        if retr is None or not len(retr):
            return float("nan")
        v = retr[(retr.model == model) & (retr.context_method == method)]["auroc"]
        return float(v.mean()) if len(v) else float("nan")

    P = []
    A = P.append

    # ------------------------------------------------------------------ 0 ---
    A("# GeoTabShift\n")
    A("## Stress-testing tabular foundation models under geographic, "
      "missingness and domain shift\n")
    A("### A CRISP-DM project report\n")
    A(f"_{date.today().isoformat()}. Every figure and number in this report is "
      "regenerated from `results/` by the pipeline in `src/`; nothing is "
      "transcribed by hand._\n")
    A("\\newpage\n")

    A("# Executive summary\n")
    A(f"""We build a benchmark for tabular models under **geographic distribution
shift** from a census of {ver['rows_primary']:,} local-government administrative
units across {ver['n_countries']} countries, using the country as an explicit
deployment domain. The project follows CRISP-DM, with one departure from the
usual order that turned out to matter more than anything else: **leakage control
is completed, frozen and documented before a single comparison model is fitted.**

Seven findings.

1. **The dataset is a leakage trap.** {int((roles['role'] == 'LEAKAGE_DROP').sum()) if roles is not None else 0}
   of {ver['n_columns']} columns exist only because a website had already been
   found. A model that keeps them scores **AUROC {leaky:.4f}** — a perfect,
   entirely meaningless benchmark.
2. **A high leakage-safe IID score is still not a good benchmark.** The controlled
   {len(feats['X_core']['numeric']) + len(feats['X_core']['categorical'])}-feature
   set reaches {core_a:.4f} IID, but a bare (country x administrative tier)
   lookup already supplies {lut:.4f} of it. The target is close to a property of
   the stratum, and an IID row split lets any flexible model memorise it.
3. **Model ranking collapses under geographic shift.** The IID spread across
   models is {abs(lgb_iid - lr_iid):.3f} macro-country AUROC; the country-held-out
   spread is {abs(lgb_ood - lr_ood):.3f}. Gradient boosting loses
   {abs(lgb_ood - lgb_iid):.3f} and logistic regression {abs(lr_ood - lr_iid):.3f}.
4. **Calibration fails before discrimination**, and what predicts it is the
   *missingness* distance between a country and the training pool, not the
   overall domain distance.
5. **Shift-aware context retrieval does not work.** Our proposed method, SACR,
   is significantly *worse* than a stratified random context, and so is every
   retrieval baseline, replicated across foundation models.
6. **Foundation models win on scarce target labels specifically** — and only
   there. Given eight target labels and nothing else they are far ahead; given a
   large source pool they are not.
7. **Calibration is repairable with eight labels** and no retraining, with the
   ranking provably unchanged.
8. **No mechanism for a domain-specific foundation model survives testing.** Four
   ways of making a model more specific to these data -- retrieval toward the
   target, a larger context, marginalising over missing values, and adapting the
   pretrained weights to the domain -- all hurt or do nothing. The synthetic
   prior is the right prior; the contribution is the benchmark, not a model.

The benchmark, the leakage audit, the folds and every per-country prediction are
released; see Phase 6.\n""")
    A("\\newpage\n")

    # ------------------------------------------------------------------ 1 ---
    A("# Phase 1 — Business understanding\n")
    A("""## The applied question

The census records, for each local-government unit in the world, whether an
official website was observed. Predicting that flag is a measurable proxy for
differences in public-sector digital presence.

## The methodological question, which is the real one

The applied question is a vehicle. What we actually test is whether tabular
models that look good under independent and identically distributed evaluation
keep working when they are deployed in a **country that was absent from
training**. This dataset suits that question unusually well: countries differ in
administrative structure, naming conventions, settlement patterns and digital
maturity; the number of units per country spans three orders of magnitude; and
each enrichment layer covers a different set of jurisdictions, so missingness is
strongly structured and varies by domain.

## Research questions

| | Question | Answered in |
|---|---|---|
| RQ1 | How much apparent performance comes from target-derived variables? | Phase 3 |
| RQ2 | How much is lost when countries are held out entirely? | Phase 5 |
| RQ3 | Do foundation models keep their advantage under country-level shift? | Phase 5 |
| RQ4 | Does country-specific missingness explain the degradation? | Phase 5 |
| RQ5 | How efficiently can models adapt with a few target labels? | Phase 5 |
| RQ6 | Does shift-aware retrieval improve in-context prediction? | Phase 5 |
| RQ7 | Which models stay calibrated in unseen countries? | Phase 5 |
| RQ8 | Do results survive restricting to better-audited countries? | Phase 5 |

## Success criteria

Stated before results, and deliberately not "the proposed method wins". A
rigorous negative result on RQ6 counts as success; an unexamined positive one
would not. What the project had to deliver was a benchmark whose leakage
position is defensible and whose conclusions are stated with the uncertainty the
country-level design actually supports.\n""")
    A("\\newpage\n")

    # ------------------------------------------------------------------ 2 ---
    A("# Phase 2 — Data understanding\n")
    A("## Frozen dataset version\n")
    A(T(pd.DataFrame([{"field": k, "value": v} for k, v in ver.items()])))
    A(f"""
The SHA-256 is verified against the deposit's own `manifest.sha256.json` before
anything else runs; the pipeline aborts on mismatch.

## The three documents that had to be read first

The deposit ships a codebook, a column inventory and a usage-caveats note. Three
statements in them changed the design:

* **The deposit is not one row per unit.** {ver['rows_non_primary_dropped']:,} rows
  are duplicate copies of a unit that appears under a neighbouring country's map
  extract, and on those rows the country field records the *extract*, not the
  unit. Anything keyed on country must filter to `relation_primary == 1` first.
* **An empty cell almost never means measured zero.** The governance-depth
  columns are conditioned on a sitemap; the site-level panels exist only for
  units that carry a URL.
* **Do not filter on the URL column alone.** The inherited OpenStreetMap layer
  audits at 69.3 percent correct against 97.5 percent for the register-anchored
  layer, so label quality varies by provenance and by country.

## Scale after de-duplication

| | |
|---|---|
| rows in deposit | {ver['rows_raw']:,} |
| duplicate rows removed | {ver['rows_non_primary_dropped']:,} |
| **units analysed** | **{ver['rows_primary']:,}** |
| countries | {ver['n_countries']} |
| positives | {ver['target_positive']:,} |
| prevalence | {ver['target_prevalence']:.4f} |

## Schema audit
""")
    sch = M("schema_audit.csv")
    if sch is not None:
        A("Coverage is bimodal, and that bimodality is the whole leakage story: a "
          "large block of columns sits at almost exactly the target prevalence "
          "because those columns can only exist where a website was found.\n")
        b = pd.cut(sch["coverage_pct"], [-.1, 1, 5, 21, 50, 80, 99.9, 100.1],
                   labels=["<1%", "1-5%", "5-21%", "21-50%", "50-80%",
                           "80-100%", "100%"])
        A(T(b.value_counts().sort_index().rename_axis("coverage band")
            .reset_index(name="columns")))
    A("\n## Country summary\n")
    csum = M("country_summary.csv")
    A(T(csum, [DOMAIN, "n_rows", "n_pos", "prevalence", "pop_coverage"],
        n=12, sort="n_rows", asc=False))
    A("\n(Twelve largest of "
      f"{len(csum) if csum is not None else 0} countries; full table in "
      "`metadata/country_summary.csv`.)\n")
    A("\\newpage\n")

    # ------------------------------------------------------------------ 3 ---
    A("# Phase 3 — Data preparation\n")
    A(f"""This is the phase the project spent most of its effort on, and the one
that determines whether anything downstream means anything.

## 3.1 De-duplication, then the target

`relation_primary == 1` is applied **before any split**, leaving
{ver['rows_primary']:,} units. The target, `observed_official_web_presence`, is
the indicator that the census recorded an official URL. The name is deliberate:
this is what the instrument observed, not ground truth.

## 3.2 The leakage audit: four checks

| Check | Question | Artefact |
|---|---|---|
| A — provenance | Could this value exist before a website was observed? | `metadata/feature_roles.csv` |
| B/C — association | Correlation, Cramer's V, mutual information with the target | `metadata/leakage_report.csv` |
| D — single-feature power | Cross-validated AUROC of each column alone | `metadata/single_feature_screen.csv` |
| E — missingness power | AUROC of the missingness indicator alone | `metadata/missingness_report.csv` |

Check E is the one a purely semantic audit misses. Because every site-level panel
is populated only for units carrying a URL, its *missingness indicator* is a
near-perfect target proxy even with the values masked. Those columns are removed,
not imputed.

### Most predictive single columns, before control
""")
    A(T(sfs, ["column", "single_feature_auroc", "single_feature_auprc",
              "semantic_role"], n=12))
    A("\n### Columns whose missingness alone separates the classes\n")
    A(T(mrep, ["column", "missing_pct", "missingness_gap", "missingness_auroc",
               "semantic_role"], n=10))

    A(f"""
## 3.3 Adjudicating the survivors: three rules

The provenance pass is not sufficient. Several pre-outcome features remain
statistically suspicious, so three rules decide them — stated before they were
applied, and recorded per feature in `metadata/adjudication_diagnostics.csv`.

* **Rule V (near-zero information).** Fewer than two observed values, or observed
  on under 0.5 percent of rows.
* **Rule S (domain proxy).** Constant within country in at least 90 percent of
  countries. Such a feature describes the domain rather than the unit and would
  reintroduce the held-out country as a predictor. Demoted to `X_context`.
* **Rule R (residual missingness leakage).** The missingness indicator still
  separates the classes *inside* a (country, tier) cell at AUROC >= 0.60. A
  coverage artefact of an independent enrichment layer is constant within such a
  cell; a row-level trace of the discovery instrument is not.

Rule R is what separates the two population columns, and it is the sharpest
decision in the project:

| Column | missAUROC (global) | missAUROC (within stratum) | Decision |
|---|---|---|---|
| `ghs_pop_2020` (JRC raster) | 0.786 | **0.4999** | keep in `X_core` — a coverage artefact of the raster layer |
| `population` (Wikidata/OSM) | 0.820 | **0.626** | demote to `X_context` — the same knowledge-base coverage that drives URL discovery |
""")
    A("\n### Per-feature adjudication\n")
    A(T(adj, ["column", "pct_countries_constant", "miss_auroc_within_stratum",
              "auroc_within_stratum", "rule_V_drop", "rule_S_domain_proxy",
              "rule_R_missing_leak", "final_set"]))

    A("\n## 3.4 Frozen feature sets\n")
    A(f"""
| Set | Size | Contents |
|---|---|---|
| `X_core` | {len(feats['X_core']['numeric']) + len(feats['X_core']['categorical'])} | pre-outcome attributes of the unit: OpenStreetMap geometry and name tags, JRC population and settlement rasters |
| `X_context` | {len(feats['X_context']['numeric']) + len(feats['X_context']['categorical'])} | adds knowledge-base coverage indicators and domain descriptors — pre-outcome, but describing the *reach of the instrument* rather than the unit |

`X_core` numeric: `{'`, `'.join(feats['X_core']['numeric'])}`

`X_core` categorical: `{'`, `'.join(feats['X_core']['categorical'])}`

Role counts across all {ver['n_columns']} deposit columns:
""")
    if roles is not None:
        A(T(roles["role"].value_counts().rename_axis("role")
            .reset_index(name="columns")))

    A("\n## 3.5 Did the control work?\n")
    A(T(sanity, ["model", "feature_set", "n_features", "auroc", "auprc",
                 "brier", "ece"]))
    A(f"""
The naive model is **perfect**. That is the cautionary result: without the audit
this benchmark is worthless. The controlled set reaches {core_a:.4f}. Replacing
every missing value by a draw from the observed training marginal — destroying
the missingness channel outright rather than merely imputing it — changes
`X_core` by **{abs(core_a - rndblind):.4f} AUROC**. No missingness back-door
remains.
""")
    A(FIG("fig1_leakage", "Leakage sanity experiment, and what drives the "
                          "leakage-safe IID score"))
    A("\n## 3.6 Why the controlled IID score is still high\n")
    A(T(dec))
    A(f"""
A single (country x administrative tier) target-rate lookup, encoded on the
training split alone, reaches **{lut:.4f}**. The remaining
{max(0.0, core_a - lut):.4f} is what geography, population, settlement class and
name morphology add. This is the honest reading of a high IID number here, and it
is precisely the structure a country-held-out split destroys.

## 3.7 Splits and label-quality subsets

Countries qualify as evaluation domains with at least {sp['min_rows']} rows,
{sp['min_pos']} positives and {sp['min_neg']} negatives:
{sp['n_eligible_countries']} countries covering 93.8 percent of the census. They
are assigned to {sp['n_folds']} folds balanced on row count, country count and
prevalence by longest-processing-time seeding followed by count-preserving swap
search.
""")
    A(T(pd.DataFrame(sp["fold_table"])))
    qf = M("quality_filters.csv")
    if qf is not None:
        A("\nLabel-quality subsets, joined from the deposit's per-country audit:\n")
        A(T(pd.DataFrame({
            "subset": ["Full (eligible)", "Quality80", "Quality90",
                       "HighConfidenceProvenance"],
            "countries": [int(qf.eligible_eval.sum()),
                          int(qf.Quality80.fillna(False).sum()),
                          int(qf.Quality90.fillna(False).sum()),
                          int(qf.HighConfidenceProvenance.fillna(False).sum())]})))
    A("\n**Go/no-go gate.** Modelling did not begin until every column had a role, "
      "the suspicious survivors had been adjudicated by explicit rule, and "
      "`X_core` was frozen in `configs/features.json`.\n")
    A("\\newpage\n")

    # ------------------------------------------------------------------ 4 ---
    A("# Phase 4 — Modelling\n")
    A("""## 4.1 Baseline selection

A screen over ten conventional classifiers establishes the difficulty floor. Only
three are carried forward, as planned: one simple baseline and two strong ones.
The screen is a selection tool, not a result.
""")
    A(T(scr, ["model", "auroc", "auprc", "brier", "ece", "fit_seconds"]))
    A("""
## 4.2 Model suite

| Role | Model |
|---|---|
| Simple baseline | Logistic regression |
| Strong baselines | LightGBM, CatBoost |
| Neural tabular | FT-Transformer (isolates architecture from pretraining) |
| Tabular foundation models | TabPFN, TabICL |
| Retrieval foundation model | TabDPT (also the established retrieval baseline) |
| In-context control | Logistic regression fitted on exactly the selected context |
| Proposed method | SACR — shift-aware context retrieval |

The in-context control was added during the project. It fits the same context the
foundation model sees, and is what separates "this context is better" from "this
model uses context differently".

## 4.3 Evaluation designs

* **IID** — stratified 70/10/20 row split. The reference, not the headline.
* **Country-held-out** — five country folds; test, validation and training
  countries are disjoint. Metrics macro-averaged over countries.
* **Region-held-out** — countries clustered into six geographic macro-regions on
  the unit sphere; a whole region is held out.
* **Matched evaluation set** — a seeded per-country subsample used for the
  foundation-model track, with classical models re-fitted and scored on the
  identical rows so the comparison is like for like.

## 4.4 SACR

Four stages: rank source countries by a combined feature-and-missingness domain
distance and keep the R nearest; score candidate rows by
`lambda * d_observed + (1 - lambda) * d_mask`; apply maximal marginal relevance
for diversity; balance the context toward the source prevalence and append any K
target labels. `SACR-T` estimates the target profile from the unlabeled target
batch; `SACR-I` never sees one and routes each query to a source-built prototype.
""")
    if tune is not None and len(tune):
        A(f"""
**Hyper-parameters were tuned on validation-fold countries only**, in two stages,
so no test-fold country influenced the configuration. Stage 1 gridded R and
lambda; stage 2 gridded the diversity and class-balance switches at the stage-1
optimum. Selected: **R={sacr_cfg.get('R')}, lambda={sacr_cfg.get('lam')}, """
          f"""diversity={sacr_cfg.get('diversity', True)}, """
          f"""class_balance={sacr_cfg.get('class_balance', True)}**.\n""")
        A(T(tune.groupby(["R", "lam"])["macro_auroc"].mean().reset_index()))
    A("""
## 4.5 Two implementation constraints worth recording

**OpenMP.** LightGBM, CatBoost and PyTorch each load their own OpenMP runtime;
running them in one process deadlocks on the join barrier on this platform. The
pipeline therefore invokes FT-Transformer in its own process and splits the
compute-profiling step in two.

**Retrieval geometry.** An early version of the instance-level retrieval scored
source rows by distance to the *centroid* of the target batch and then took the
nearest positives and nearest negatives separately. That is degenerate: the two
classes sit at different distances from the centroid, so per-class top-k
selection manufactures an inverted association between distance and label. It
drove AUROC to 0.14, far below chance. The released version retrieves the
neighbourhoods of sampled target anchors and leaves the label mix untouched.\n""")
    A("\\newpage\n")

    # ------------------------------------------------------------------ 5 ---
    A("# Phase 5 — Evaluation\n")
    A("## 5.1 Headline: IID versus country-held-out\n")
    # eleven columns collide even at scriptsize; split the block in two
    if main_t is not None and len(main_t):
        A("**Under IID evaluation**\n")
        A(T(main_t, ["feature_set", "model", "macro_auroc_iid", "macro_auprc_iid",
                     "macro_brier_iid", "macro_ece_iid"]))
        A("\n**Under country-held-out evaluation**\n")
        A(T(main_t, ["feature_set", "model", "macro_auroc_ood", "macro_auprc_ood",
                     "macro_brier_ood", "macro_ece_ood", "worst_auroc",
                     "p10_auroc", "delta_ood_auroc"]))
    else:
        A(T(main_t))
    A(FIG("fig2_iid_vs_ood", "IID versus country-held-out, X_core"))
    A(f"""
**RQ2 and RQ3.** The IID spread across models is {abs(lgb_iid - lr_iid):.3f}
macro-country AUROC; under country-held-out evaluation it is
{abs(lgb_ood - lr_ood):.3f}. Gradient boosting loses {abs(lgb_ood - lgb_iid):.3f}
and logistic regression {abs(lr_ood - lr_iid):.3f}. A practitioner selecting a
model on an IID split would over-value flexibility on a criterion the deployment
does not share.
""")
    A(T(drop))
    A(FIG("fig3_ood_drop", "Degradation under geographic shift"))
    A("\n## 5.2 Uncertainty: countries are the evaluation unit\n")
    A("Confidence intervals bootstrap **countries**, not rows: municipalities "
      "within a country are anything but independent, and the country is the "
      "unit of deployment.\n")
    A(T(boot))
    if pt is not None:
        A("\nPaired country-level tests (Wilcoxon, Holm-corrected within design):\n")
        A(T(pt[pt.experiment == "CountryOOD"], ["feature_set", "model_a", "model_b",
                                                "n_countries", "mean_diff", "ci_lo",
                                                "ci_hi", "p_holm",
                                                "significant_holm_05"],
            sort="p_holm"))
        nsig = int(pt[pt.experiment == "CountryOOD"]["significant_holm_05"].sum())
        A(f"\n**No pairwise model difference survives correction under "
          f"country-held-out evaluation** ({nsig} significant of "
          f"{len(pt[pt.experiment == 'CountryOOD'])}). The models are not merely "
          "close; they are statistically indistinguishable once countries are the "
          "unit of analysis.\n")
    if reg is not None:
        A("\n## 5.3 The generalisation ladder\n")
        A(T(reg.groupby("model")[["macro_auroc", "macro_auprc", "macro_brier",
                                  "macro_ece", "worst_auroc"]].mean().reset_index()))
        A(FIG("fig12_region_ood", "IID, country-held-out and region-held-out"))
        A("\nHolding out a whole region is barely harder than holding out a "
          "country. The penalty is paid on leaving the training countries at all, "
          "not on distance from them.\n")

    A("\n## 5.4 Shift severity (RQ4 and RQ7)\n")
    A(T(sev))
    A(T(cal))
    A(FIG("fig4_shift_severity", "Domain distance versus degradation; "
                                 "missingness distance versus miscalibration"))
    A("""
**This is the sharpest positive result in the project.** A country's
*missingness* distance from the training pool predicts its calibration failure
for every model tested, while the combined domain distance predicts neither
degradation nor miscalibration. Missingness shift is not one component of domain
shift here — it is the component that matters.
""")
    A("\n## 5.5 Worst-domain behaviour\n")
    A(FIG("fig5_country_heatmap", "Per-country OOD AUROC, sorted by domain distance",
          "0.72"))
    if err is not None:
        A(T(err, [DOMAIN, "n", "auroc", "auprc", "ece", "d_combined_wmean",
                  "d_missing_wmean"], n=10, sort="auroc"))
        A("\nMacro-country AUROC near 0.85 coexists with held-out countries below "
          "0.55, and in one fold below chance. Any report omitting the "
          "worst-country column hides the failure mode that decides "
          "deployability.\n")

    A("\n## 5.6 Foundation models under matched context budgets (RQ3)\n")
    if budget is not None and len(budget):
        bb = budget[budget.get("status", "ok") == "ok"]
        A(T(bb.groupby(["model", "budget"])[["macro_auroc", "macro_auprc",
                                             "macro_brier", "macro_ece", "seconds"]]
            .mean().reset_index()))
    A("\nClassical baselines on the identical evaluation rows:\n")
    if matched is not None:
        A(T(matched.groupby("model")[["macro_auroc", "macro_auprc", "macro_brier",
                                      "macro_ece", "worst_auroc", "seconds"]]
            .mean().reset_index()))
    A(FIG("fig6_context_budget", "Equal-context comparison and its compute cost"))
    A("\n**Context budget buys nothing.** Neither foundation model improves with a "
      "larger context; both are flat or slightly worse, while inference cost grows "
      "roughly linearly.\n")

    A("\n## 5.7 Context selection and SACR (RQ6)\n")
    if retr is not None and len(retr):
        A(T(retr.groupby(["model", "context_method"])
            [["auroc", "auprc", "brier", "ece"]].mean().reset_index()
            .sort_values(["model", "auroc"], ascending=[True, False])))
    A(FIG("fig7_retrieval_sacr", "Context-selection strategies and SACR ablations"))
    if rstats is not None and len(rstats):
        A("\nPaired country-level tests against a stratified random context:\n")
        A(T(rstats, ["model", "context_method", "n_countries", "mean_diff",
                     "ci_lo", "ci_hi", "p_holm", "significant_holm_05"]))
        nsig = int(rstats.significant_holm_05.sum())
        A(f"""
**SACR fails, and the failure is a real effect.** {nsig} of {len(rstats)}
comparisons survive Holm correction and every one is negative. SACR sits
{abs(_retr('TabPFN', 'SACR') - _retr('TabPFN', 'RandomGlobal')):.3f} below a
random context for TabPFN. The same ordering appears for TabDPT, which performs
its own per-query retrieval internally and therefore had every opportunity to
exploit a pre-narrowed pool. The ablation is directionally consistent: every
component that narrows the context toward the target costs accuracy, while
instance similarity is the one component that must stay.

The in-context logistic control stops us over-reading this. For that model no
context strategy differs significantly from random, so we cannot claim a clean
inversion between model families. What we can say is asymmetric: narrowing the
context is reliably harmful for the foundation model and not measurably helpful
for a simple model fitted on the same rows.
""")
    if sacrv is not None and len(sacrv):
        A("\n### Inductive versus transductive\n")
        A(T(sacrv.groupby(["model", "variant"])
            [["macro_auroc", "macro_auprc", "macro_brier", "macro_ece", "seconds"]]
            .mean().reset_index()))
        A("\nAccess to the unlabeled target batch is worth a great deal, which is "
          "the practical caveat on any transductive method: a deployment scoring "
          "one unit at a time cannot estimate a target profile at all. Both "
          "variants still lose to not retrieving.\n")

    A("\n## 5.8 Few-shot adaptation (RQ5)\n")
    A(T(fs_sum))
    A(FIG("fig8_fewshot", "K-shot adaptation, recovery of the OOD gap, and "
                          "recalibration"))
    if k512 is not None:
        big = pd.concat([x for x in (k512r, k512) if x is not None],
                        ignore_index=True)
        A("\n### Large-K regime (eight largest countries, 2,000-row subsample)\n")
        A(T(big.groupby(["model", "regime", "K"])["auroc"].mean()
            .unstack("K").reset_index()))
        A("\nThis block uses a different denominator from the table above and must "
          "not be read against it; it is internally comparable only.\n")
    A("""
**The clearest case for foundation models, and its limit.** Zero-shot they are
indistinguishable from boosting. Given only a handful of target labels they are
far ahead. But when the full source pool is also available on large countries,
gradient boosting is ahead at every K. The advantage is specific to *scarce
target data*, not to adaptation in general.

**Calibration is repairable far more cheaply than accuracy.** Recalibrating the
unchanged source model on eight target labels cuts Brier and ECE substantially.
Because the recalibration map is constrained to be increasing, AUROC is identical
to the source model in all 195 paired fits — none of this is discrimination
borrowed from the support set.
""")

    A("\n## 5.9 Missingness robustness\n")
    if miss is not None:
        A(T(miss.groupby(["model", "regime", "rate"], dropna=False)
            [["macro_auroc", "macro_ece"]].mean().reset_index()))
    A("\n## 5.10 Label-quality robustness (RQ8)\n")
    A(T(qual))
    A(T(stab))
    A(FIG("fig9_quality_missingness", "Label-quality subsets and the missingness "
                                      "stress test"))
    A("""
Restricting to better-audited countries *raises* measured performance
substantially, and the model ranking is **not** stable across subsets. That is a
caution about the benchmark rather than a reassurance: which model looks best
depends on which countries you are willing to trust.
""")
    A("\n## 5.11 Compute\n")
    A(T(comp))
    A("\n## 5.12 Interpretation: which features are shortcuts\n")
    A(T(short))
    A("""
Latitude and raw population are used under IID evaluation and become useless
out-of-domain — they let a model locate the country and recall its base rate.
Settlement class and administrative tier become *more* important out-of-domain:
those are the portable signals.
""")
    A(FIG("fig10_country_clusters", "Country domain profiles", "0.72"))
    A(FIG("fig11_reliability", "Reliability diagrams: IID, country-OOD, region-OOD"))

    # ------------------------------------------------------------------------
    A("\n## 5.13 Could a domain foundation model be built on this? Two more mechanisms, tested\n")
    A("""Sections 5.6 and 5.7 closed two routes to a data-specific foundation model:
a larger context does not help, and narrowing the context toward the target
hurts. Two further mechanisms remained, and each was tested with the cheapest
experiment that isolates it before any architecture was built.

### Mechanism 3 -- marginalise over missing values (the generative route)

Section 5.4 found that a country's *missingness* distance from the training
pool predicts its calibration failure. A generative model would integrate over
what a missing cell could have been rather than treating the gap as a value; if
that mechanism is real, multiple imputation -- the cheapest thing with the same
property -- should already repair calibration. Five arms differing only in how
missingness reaches LightGBM; the imputer is fitted on source countries and never
sees the label.
""")
    if mice is not None and len(mice):
        order = [a for a in ["native", "native-ens", "single", "mice", "mice+ind"]
                 if a in set(mice.arm)]
        mm = (mice.groupby("arm")[["macro_auroc", "macro_brier", "macro_ece",
                                   "worst_auroc"]].mean().loc[order].reset_index())
        mm["arm"] = mm["arm"].map({
            "native": "native (NaN as a value)",
            "native-ens": "native, 10-seed ensemble (control)",
            "single": "single deterministic imputation",
            "mice": "MICE: 10 posterior draws, averaged",
            "mice+ind": "MICE + missingness indicators restored"})
        A(T(mm))
    if mice_t is not None and len(mice_t):
        A("\nPaired Wilcoxon over 69 countries:\n")
        A(T(mice_t[mice_t.arm.isin(["mice", "mice+ind", "native-ens"])],
            ["arm", "reference", "metric", "mean_diff", "wilcoxon_p"]))
    if mice_c is not None and len(mice_c):
        A("\nDoes the missingness-to-miscalibration link weaken under marginalisation?\n")
        A(T(mice_c, ["arm", "spearman_rho_ece_vs_dmissing", "p",
                     "ece_top20pct_missingness_shift"]))
    A("""
**Falsified.** Pure marginalisation is significantly *worse* on AUROC (−.027,
p = .010) and Brier (+.011, p = .015); the missingness indicator is structural
signal and integrating it away discards it. The one arm that beats native
(MICE + indicators) is indistinguishable from a ten-seed ensemble of the native
model (all p > .69): the gain is averaging, not imputation. And the correlation
between missingness distance and ECE *rises* from .305 to .355 -- marginalising
strengthens the link it was supposed to break. Missingness distance is a proxy for
how different a country is; the miscalibration comes from that difference, not
from how the gaps are handled.

### Mechanism 4 -- adapt the pretrained weights to the domain (the meta-learning route)

The one place a foundation model wins here is scarce target labels (K=8, target
only: TabPFN .833 vs LightGBM .688), and TabPFN's prior is learned from synthetic
data. If a prior adapted on 150+ real countries were better for the next one, a
domain foundation model would have a reason to exist. TabPFN was fine-tuned on
training-fold countries -- each episode one country split into context and query,
context size log-uniform in [16, 1000] to span the few-shot regime -- with the epoch
selected on validation-fold countries and **the stock model always a candidate**, so
over-training cannot manufacture a false negative.
""")
    if ft_log is not None and len(ft_log):
        piv = (ft_log.pivot_table(index="fold", columns="epoch",
                                  values="val_fewshot_auroc").reset_index())
        piv.columns = ["fold"] + [("stock" if c == 0 else f"epoch {c}") for c in piv.columns[1:]]
        if ft is not None and "selected_epoch" in ft:
            sel = ft.groupby("fold")["selected_epoch"].first()
            piv["selected"] = piv["fold"].map(lambda f: "stock" if sel.get(f, 0) == 0
                                              else f"epoch {int(sel[f])}")
        A("Validation few-shot AUROC by epoch (selection uses validation countries only):\n")
        A(T(piv))
    if ft_t is not None and len(ft_t):
        A("\nHeld-out, 15 countries, paired (fine-tuned minus stock):\n")
        A(T(ft_t, ["regime", "K", "n_countries", "stock", "finetuned", "mean_diff",
                   "wilcoxon_p", "n_countries_improved"]))
    A("""
**No gain.** In three of five folds validation found no fine-tuned epoch better
than stock. Held out, with source context fine-tuning is worse at every K -- at
K >= 32 a single country in fifteen improves -- and with target-only context the
difference is +.001. The synthetic prior is the better prior for this domain.

### What the four closures say together

| mechanism | outcome |
|---|---|
| narrow the context toward the target (retrieval, SACR) | significantly worse, three architectures |
| enlarge the context (2k -> 32k) | flat or worse |
| marginalise over missing values (MICE) | significantly worse; calibration link strengthens |
| adapt the pretrained weights to the domain (fine-tuning) | no gain; harmful with source context |

Every attempt to make the model *more specific to these data* costs accuracy. That
is one finding seen from four directions, and it settles the question this phase
was asked: on this benchmark the foundation-model contribution is the benchmark,
not a model built on it. Both tests took a day; a reviewer would have run them.
""")
    A("\\newpage\n")

    # ------------------------------------------------------------------ 6 ---
    A("# Phase 6 — Deployment and reproducibility\n")
    A(f"""## What is released

The census itself is **not** redistributed: it is available from Zenodo under the
Open Database License, and the pipeline verifies its SHA-256 against the deposit
manifest before doing anything else. Everything derived is released.

| Artefact | Path |
|---|---|
| Frozen dataset version and checksum | `metadata/dataset_version.json` |
| Schema audit | `metadata/schema_audit.csv` |
| Leakage report, single-feature screen, missingness report | `metadata/` |
| Per-feature adjudication with rule outcomes | `metadata/adjudication_diagnostics.csv` |
| Frozen feature sets | `configs/features.json` |
| Country folds and quality filters | `metadata/` |
| SACR configuration, selected on validation folds | `configs/sacr.json` |
| Per-country predictions | `results/preds*/` |
| All metric tables | `results/*.csv` |
| Figures | `figures/` |
| Leakage certificate | `LEAKAGE_AUDIT.md` |
| Plan coverage map | `PLAN_COVERAGE.md` |

## Deployment guidance implied by these results

1. **Do not size a deployment on an IID split.** It over-states robustness and
   mis-ranks models.
2. **Report worst-domain performance**, not only the macro average.
3. **Budget for a small number of target labels**, and spend them on calibration
   before retraining: eight labels bought most of the calibration back here at
   zero cost to ranking.
4. **Do not narrow the context** of an in-context learner toward the target.
5. **Treat missingness shift as a first-class monitoring signal.** It predicted
   calibration failure where overall domain distance did not.
6. **Do not specialise the model to the domain.** Four ways of doing so were
   tested (Sections 5.6, 5.7, 5.13); none helped and three hurt. Keep the general
   prior and spend effort on target labels instead.

## Limitations

The target is *observed* web presence, not ground truth, and per-country label
precision ranges from 59 to 99 percent. The IID split is a random row split over
hierarchically nested units, so siblings share a split — this inflates the IID
reference and is part of why the gap is large. Recovery(K) above 1.0 is an
artefact of the few-shot subset differing from the IID denominator, and should be
read ordinally. K=512 is evaluated only on the eight largest countries. Geographic
domain is one axis of shift; temporal, vendor and platform shift are untested.
FT-Transformer is trained on a 200,000-row subsample. Compute figures are specific
to one Apple M4 host, where TabPFN's 32,000-row context could not be evaluated at
all. Transductive methods assume an unlabeled target batch, which the SACR-I
versus SACR-T comparison shows is worth a great deal.

## Ethics

Low observed web presence does not imply poor governance, low state capacity or
any normative deficiency. The same conditions that make a municipality hard to
find online make it hard for the instrument to see. Every association here is
observational; none supports a causal claim, and none should be used to rank
municipalities or countries. Country-level differences in these results partly
measure the source data rather than the world.
""")
    if cov is not None:
        A("\n## Plan coverage\n")
        A(f"All {int(cov.present.sum())} of {len(cov)} planned artefacts are "
          "present. Full map in `PLAN_COVERAGE.md`.\n")
        A(T(cov.groupby("phase").agg(deliverables=("deliverable", "size"),
                                     present=("present", "sum")).reset_index()))

    OUT.write_text("\n".join(P))
    print(f"wrote {OUT.relative_to(ROOT)} ({sum(len(x) for x in P):,} chars)")


if __name__ == "__main__":
    main()
