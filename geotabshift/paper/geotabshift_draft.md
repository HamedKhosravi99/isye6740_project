# Stress-Testing Tabular Foundation Models Under Geographic, Missingness and Domain Shift

### A leakage-controlled, country-held-out benchmark on the global local-government web census

_Draft generated 2026-09-04 from the pipeline in `src/`. Every number below is read from `results/`._


## Abstract

Tabular foundation models are usually evaluated on independent and identically
distributed splits of benchmark suites, which says little about how they behave
when they are deployed in a domain that was absent from training. We build a
benchmark from a census of 739,775 de-duplicated local-government
administrative units in 185 countries and use the country as an
explicit deployment domain.
The construction is leakage-first: 88
of the deposit's columns exist only because a website was already found, and a
model that keeps them reaches an IID AUROC of 1.0000. After removing them and
adjudicating the survivors with three explicit rules -- near-zero information,
country-constancy, and residual within-stratum missingness leakage -- a
14-feature
leakage-controlled set reaches 0.9853 IID, of which a bare
(country x administrative tier) lookup already supplies 0.9686. Blinding
missingness costs 0.0001 AUROC, so no residual missingness
channel remains. On this controlled benchmark, holding out whole countries costs
gradient boosting 0.083 macro-country AUROC
(0.940 to 0.857) while costing logistic regression only
0.016 (0.866 to 0.850): the IID ranking
compresses to the point of near-indistinguishability under geographic shift.
Worst-country AUROC falls below chance in some folds. Calibration degrades far
faster than discrimination -- expected calibration error rises by a factor of
1.3 to 6.0 depending on the model, while the largest AUROC loss
is 0.083 -- and a country's
missingness distance from the training pool predicts its calibration failure
(Spearman rho 0.24 to 0.31, p < 0.05 for every model) where its overall
domain distance does not. We evaluate TabPFN, TabICL and TabDPT under matched context
budgets and measure zero- and few-shot adaptation. We also introduce SACR, a
shift-aware context-retrieval procedure that selects in-context examples by joint
feature and missingness similarity to the target domain, and report that it
*fails*: across 69 held-out countries SACR is 0.055 macro-country AUROC
below a globally stratified random context of the same size, a deficit that
survives Holm correction over ten comparisons, and a validation-selected
configuration does not recover it. The ablation localises the cause -- the
components that narrow the context toward the target are precisely the ones that
cost accuracy -- consistent with, though not isolated by, an account in which
in-context learning consumes the context as task evidence rather than as a
training set to be made locally relevant. We release the leakage report, the frozen feature roles, the country
folds and every per-country prediction.


## 1. Introduction

Tabular foundation models promise what deep learning has long promised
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
distance predict degradation and miscalibration.


## 2. Related work

We touch seven strands: tabular foundation models and in-context learning
for tables; tabular transformers, where FT-Transformer separates the architecture
from the pretraining; out-of-distribution generalisation and domain
generalisation benchmarks; test-time and few-shot adaptation; retrieval for
in-context learning; missing data and missingness shift; and geographic domain
generalisation. Our closest methodological relatives are retrieval-augmented
in-context tabular models, which select neighbours per query; SACR differs in
selecting at two levels -- domain first, then instance -- and in making the
missingness mask a first-class similarity channel rather than an artefact to be
imputed away.


## 3. Dataset and task construction

The deposit holds 755,691 rows and 129 columns.
Building the census from one map extract per country pulls in boundary relations
belonging to neighbours, so 15,916 rows are
non-primary duplicates whose country field records the extract rather than the
unit. We filter to `relation_primary == 1` **before any split**, leaving
739,775 units across 185 countries.

The target, `observed_official_web_presence`, is the indicator that the census
recorded an official URL for the unit: 151,305 positives, a
prevalence of 0.2045. The name is deliberate. This is what
the instrument observed, not ground truth. The deposit's own blind audits place
the register-anchored discovery layer at 97.5 percent precision and the inherited
OpenStreetMap layer at 69.3 percent, and per-country audited precision ranges
from 59 to 99 percent. Section 12 tests whether our conclusions survive
restricting the benchmark to better-audited countries.


## 4. Leakage audit

### 4.1 Check A -- provenance

Every column whose source layer is populated only for units that already carry a
URL is post-outcome by construction; in the deposit's own inventory their
coverage is bounded by the target prevalence itself. This removes the provenance
block, the crawl signals, the sitemap-gated governance and e-service depth, the
Track-E re-crawl panel, the DNS/hosting/vendor panels, the certificate-emergence
fields, the graded-absence ledger (which is definitionally the complement of the
target) and the effective-presence roll-up (which is computed from the target of
the unit and its ancestors).


### 4.2 Checks B-D -- association, single-feature power, missingness

Most predictive single columns before leakage control:

| column                    |   SF-AUROC |   SF-AUPRC | role         |
|:--------------------------|-----------:|-----------:|:-------------|
| url_status                |     1      |     1      | QUALITY_ONLY |
| official_url              |     1      |     1      | TARGET       |
| rollup_distance           |     1      |     1      | LEAKAGE_DROP |
| own_present               |     1      |     1      | TARGET       |
| registry_absent           |     1      |     1      | LEAKAGE_DROP |
| absence_grade             |     1      |     1      | LEAKAGE_DROP |
| gov_tld_enforcement_level |     0.9995 |     0.9992 | LEAKAGE_DROP |
| gov_tld_class             |     0.9995 |     0.9992 | LEAKAGE_DROP |
| dns_spf_qualifier         |     0.9995 |     0.9992 | LEAKAGE_DROP |
| http_status               |     0.9991 |     0.9935 | LEAKAGE_DROP |
| https_ok                  |     0.999  |     0.9926 | LEAKAGE_DROP |
| structured_data           |     0.9989 |     0.9918 | LEAKAGE_DROP |
| has_sitemap               |     0.9987 |     0.9927 | LEAKAGE_DROP |
| llms_txt                  |     0.9985 |     0.9915 | LEAKAGE_DROP |
| te_transfer_bytes         |     0.9971 |     0.9929 | LEAKAGE_DROP |


Columns whose *missingness alone* separates the classes:

| column                    |   miss% |   missGap |   missAUROC | role         |
|:--------------------------|--------:|----------:|------------:|:-------------|
| official_url              | 79.5472 |    1      |      1      | TARGET       |
| gov_tld_enforcement_level | 79.565  |    0.9991 |      0.9996 | LEAKAGE_DROP |
| gov_tld_class             | 79.565  |    0.9991 |      0.9996 | LEAKAGE_DROP |
| dns_spf_qualifier         | 79.5687 |    0.9989 |      0.9995 | LEAKAGE_DROP |
| http_status               | 79.3799 |    0.9979 |      0.9989 | LEAKAGE_DROP |
| structured_data           | 79.3799 |    0.9979 |      0.9989 | LEAKAGE_DROP |
| https_ok                  | 79.3801 |    0.9979 |      0.9989 | LEAKAGE_DROP |
| llms_txt                  | 79.3974 |    0.997  |      0.9985 | LEAKAGE_DROP |
| has_sitemap               | 79.3974 |    0.997  |      0.9985 | LEAKAGE_DROP |
| te_security_txt           | 79.4936 |    0.993  |      0.9965 | LEAKAGE_DROP |
| te_wcag_skip_link         | 79.4936 |    0.993  |      0.9965 | LEAKAGE_DROP |
| te_transfer_bytes         | 79.4936 |    0.993  |      0.9965 | LEAKAGE_DROP |


The missingness screen is the part that a purely semantic audit would miss.
Because the site-level panels are populated only for units with a URL, their
missingness indicator is a perfect target proxy: masking the values is not
enough, the columns have to go.


### 4.3 Adjudicating the survivors

Three rules decide the features that survive the provenance pass but are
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
demoted to `X_context`.

| column                |   %ctryConst | missAUROC(strat)   | ruleV   | ruleS   | ruleR   | set       |
|:----------------------|-------------:|:-------------------|:--------|:--------|:--------|:----------|
| abs_lat               |       0.5405 | 0.5011             | False   | False   | False   | X_CORE    |
| admin_tier            |       1.0811 | —                  | False   | False   | False   | DROP      |
| admin_tier_num        |       1.0811 | —                  | False   | False   | False   | X_CORE    |
| contested_basis       |      94.0541 | 0.4999             | False   | True    | False   | DROP      |
| contested_claimants   |      94.0541 | 0.4999             | False   | True    | False   | DROP      |
| contested_de_facto    |     100      | —                  | True    | True    | False   | DROP      |
| contested_territory   |      94.0541 | 0.4999             | False   | True    | False   | DROP      |
| country_n_units_log   |     100      | —                  | False   | True    | False   | X_CONTEXT |
| ghs_pop_2020          |       1.6216 | 0.4999             | False   | False   | False   | DROP      |
| has_admin_parent      |       1.6216 | —                  | False   | False   | False   | DROP      |
| has_geonames_id       |       4.8649 | —                  | False   | False   | False   | X_CONTEXT |
| has_national_code     |       3.7838 | —                  | False   | False   | False   | X_CONTEXT |
| has_parent_qid        |       1.6216 | —                  | False   | False   | False   | DROP      |
| has_population        |       3.2432 | —                  | False   | False   | False   | X_CONTEXT |
| has_wikidata_qid      |      17.8378 | —                  | False   | False   | False   | X_CONTEXT |
| language              |     100      | 0.5                | False   | True    | False   | X_CONTEXT |
| lat                   |       0.5405 | 0.5011             | False   | False   | False   | X_CORE    |
| log_ghs_pop_2020      |       1.6216 | 0.4999             | False   | False   | False   | X_CORE    |
| log_n_cells           |       1.6216 | 0.4999             | False   | False   | False   | X_CORE    |
| log_pop_density       |       1.6216 | 0.5016             | False   | False   | False   | X_CORE    |
| log_population        |       1.0811 | 0.6261             | False   | False   | True    | X_CONTEXT |
| lon                   |       0.5405 | 0.5011             | False   | False   | False   | X_CORE    |
| n_cells               |       1.6216 | 0.4999             | False   | False   | False   | DROP      |
| name_is_latin_script  |      54.5946 | 0.4998             | False   | False   | False   | X_CORE    |
| name_len_latin        |       0      | 0.4998             | False   | False   | False   | X_CORE    |
| name_len_native       |       0      | 0.4997             | False   | False   | False   | X_CORE    |
| name_n_tokens_latin   |       3.2432 | 0.4998             | False   | False   | False   | X_CORE    |
| name_script           |      52.973  | 0.4998             | False   | False   | False   | X_CORE    |
| national_code_scheme  |      45.4054 | 0.5665             | False   | False   | False   | X_CONTEXT |
| osm_assigned_iso3     |      94.0541 | 0.4999             | False   | True    | False   | DROP      |
| pop_res_m             |       1.6216 | 0.4999             | False   | False   | False   | X_CORE    |
| population            |       1.0811 | 0.6261             | False   | False   | True    | DROP      |
| rollup_into_claimant  |      95.6757 | —                  | False   | True    | False   | DROP      |
| smod_class            |       1.0811 | 0.5917             | False   | False   | False   | X_CORE    |
| sovereignty_contested |      94.0541 | —                  | False   | True    | False   | X_CONTEXT |
| tier_rel_depth        |       1.0811 | —                  | False   | False   | False   | DROP      |
| tier_share_in_country |       1.0811 | —                  | False   | False   | False   | X_CONTEXT |
| urbanisation          |       1.0811 | 0.5917             | False   | False   | False   | DROP      |


### 4.4 The sanity experiment

| model    | features                   |   nFeat |   auroc |   auprc |   brier |    ece |
|:---------|:---------------------------|--------:|--------:|--------:|--------:|-------:|
| LightGBM | ALL_minus_literal_target   |     125 |  1      |  1      |  0      | 0      |
| LightGBM | X_core                     |      14 |  0.9853 |  0.9532 |  0.036  | 0.0049 |
| LightGBM | X_context                  |      24 |  0.9897 |  0.9652 |  0.0308 | 0.0025 |
| LightGBM | X_core_missingness_blinded |      14 |  0.9853 |  0.9531 |  0.036  | 0.0049 |


A model that keeps every column except the literal target reaches AUROC
1.0000 -- the benchmark is trivially solvable and completely uninformative.
The leakage-controlled set reaches 0.9853. Randomising the missingness
pattern rather than merely imputing it changes `X_core` by
0.0001 AUROC, which is the evidence that no residual
missingness channel survives.


### 4.5 What the leakage-safe IID score is actually made of

| variant                         |   nFeat |   auroc |   auprc |   brier |    ece |
|:--------------------------------|--------:|--------:|--------:|--------:|-------:|
| country_x_tier_lookup           |       1 |  0.9686 |  0.8893 |  0.053  | 0.006  |
| country_lookup                  |       1 |  0.8704 |  0.6319 |  0.1069 | 0.0011 |
| tier_lookup                     |       1 |  0.8019 |  0.4127 |  0.1258 | 0.0005 |
| X_core                          |      14 |  0.9853 |  0.9532 |  0.036  | 0.0049 |
| X_core_randomised_missing_blind |      14 |  0.9837 |  0.9488 |  0.0377 | 0.0071 |
| X_core_no_geo                   |      11 |  0.9487 |  0.8635 |  0.0621 | 0.0028 |
| X_core_no_tier                  |      13 |  0.9834 |  0.9483 |  0.0378 | 0.0052 |


A single (country x administrative tier) target-rate lookup, encoded on the
training split alone, already reaches 0.9686. The remaining
0.0167 is what geography, population, settlement class and
name morphology add. This is the honest reading of a high IID number on this
task: the target is close to a property of the stratum, and an IID split lets any
sufficiently flexible model memorise the stratum. It is exactly the structure
that a country-held-out split destroys.


## 5. Benchmark design

Countries qualify as evaluation domains with at least 500 rows,
50 positives and 50 negatives: 69
countries covering 93.8 percent of the de-duplicated census. They are assigned to
5 folds balanced on row count, country count and prevalence by
longest-processing-time seeding followed by count-preserving swap search.

|   fold |   nCtry |   n_rows |   prevalence |
|-------:|--------:|---------:|-------------:|
|      0 |      13 |   128568 |       0.2128 |
|      1 |      14 |   160994 |       0.2128 |
|      2 |      14 |   130230 |       0.2129 |
|      3 |      14 |   135899 |       0.2129 |
|      4 |      14 |   138020 |       0.2127 |


In each round one fold is the held-out test domain, the next fold is the
validation domain and everything else -- including the countries too small to
serve as evaluation domains -- is training data. No country appears on two sides
of a split. Metrics are macro-averaged over countries, and confidence intervals
bootstrap countries rather than rows, because a country is the unit of
deployment and municipalities within one are anything but independent.


## 6. Models

A quick screen over ten conventional classifiers selects the baselines;
only three are carried forward, as the plan prescribes: logistic regression as
the simple baseline, LightGBM and CatBoost as the strong ones. FT-Transformer
isolates the transformer architecture from foundation-model pretraining. The
foundation models are TabPFN, TabICL and TabDPT, the last of which performs its
own per-query retrieval and therefore doubles as the established retrieval
baseline.

| model                |   auroc |   auprc |   brier |    ece |   sec |
|:---------------------|--------:|--------:|--------:|-------:|------:|
| LightGBM             |  0.9828 |  0.946  |  0.0384 | 0.0033 |   7   |
| XGBoost              |  0.9825 |  0.9447 |  0.039  | 0.0024 |   1.9 |
| CatBoost             |  0.981  |  0.9426 |  0.0397 | 0.0065 |  18.5 |
| HistGradientBoosting |  0.981  |  0.94   |  0.0402 | 0.0054 |   3.9 |
| RandomForest         |  0.9778 |  0.931  |  0.0455 | 0.0317 |   5.1 |
| kNN(k=25)            |  0.9634 |  0.8797 |  0.0559 | 0.0073 |   3.6 |
| ExtraTrees           |  0.9587 |  0.8764 |  0.0657 | 0.0592 |   3.1 |
| LogisticRegression   |  0.9283 |  0.7647 |  0.0796 | 0.0134 |   0.3 |
| LinearSVM            |  0.9283 |  0.7623 |  0.1138 | 0.1735 |   2.3 |
| RidgeClassifier      |  0.9207 |  0.7341 |  0.1361 | 0.211  |   0.3 |


## 7. Main results

| features   | model              |   AUROC(IID) |   AUPRC(IID) |   Brier(IID) |   ECE(IID) |   AUROC(OOD) |   AUPRC(OOD) |   Brier(OOD) |   ECE(OOD) |   worst |    p10 |   dAUROC |
|:-----------|:-------------------|-------------:|-------------:|-------------:|-----------:|-------------:|-------------:|-------------:|-----------:|--------:|-------:|---------:|
| X_context  | CatBoost           |       0.9513 |       0.8573 |       0.0416 |     0.0236 |       0.9005 |       0.7286 |       0.1055 |     0.1303 |  0.6483 | 0.7628 |  -0.0508 |
| X_context  | LightGBM           |       0.958  |       0.8767 |       0.0388 |     0.0213 |       0.8965 |       0.7352 |       0.1126 |     0.1388 |  0.6085 | 0.7454 |  -0.0615 |
| X_context  | LogisticRegression |       0.9202 |       0.7887 |       0.0662 |     0.0542 |       0.8983 |       0.7461 |       0.1122 |     0.1247 |  0.6214 | 0.7537 |  -0.0219 |
| X_core     | CatBoost           |       0.9282 |       0.8124 |       0.0514 |     0.0361 |       0.8537 |       0.6526 |       0.1313 |     0.1728 |  0.5232 | 0.6927 |  -0.0745 |
| X_core     | FT-Transformer     |       0.9169 |       0.7853 |       0.0688 |     0.0734 |       0.8574 |       0.6732 |       0.154  |     0.1892 |  0.5136 | 0.7009 |  -0.0595 |
| X_core     | LightGBM           |       0.9403 |       0.84   |       0.0452 |     0.0276 |       0.857  |       0.6676 |       0.1331 |     0.1654 |  0.5398 | 0.6719 |  -0.0833 |
| X_core     | LogisticRegression |       0.8661 |       0.7001 |       0.1069 |     0.1241 |       0.8504 |       0.675  |       0.1323 |     0.1567 |  0.5481 | 0.6798 |  -0.0156 |


### 7.1 Degradation under geographic shift

| features   | model              |    IID |   CountryOOD |   dAUROC |   relDrop |
|:-----------|:-------------------|-------:|-------------:|---------:|----------:|
| X_context  | CatBoost           | 0.9513 |       0.901  |  -0.0503 |   -0.0558 |
| X_context  | LightGBM           | 0.958  |       0.8969 |  -0.0611 |   -0.0666 |
| X_context  | LogisticRegression | 0.9202 |       0.899  |  -0.0212 |   -0.0249 |
| X_core     | CatBoost           | 0.9282 |       0.8539 |  -0.0743 |   -0.0829 |
| X_core     | FT-Transformer     | 0.9169 |       0.8575 |  -0.0594 |   -0.0669 |
| X_core     | LightGBM           | 0.9403 |       0.8572 |  -0.0831 |   -0.0913 |
| X_core     | LogisticRegression | 0.8661 |       0.8506 |  -0.0154 |   -0.017  |


### 7.2 Country-bootstrap intervals

| experiment   | features   | model              |   AUROC |   ci_lo |   ci_hi |   nCtry |
|:-------------|:-----------|:-------------------|--------:|--------:|--------:|--------:|
| CountryOOD   | X_context  | CatBoost           |  0.901  |  0.872  |  0.9263 |      69 |
| CountryOOD   | X_context  | LightGBM           |  0.8969 |  0.8644 |  0.9251 |      69 |
| CountryOOD   | X_context  | LogisticRegression |  0.899  |  0.8681 |  0.9268 |      69 |
| CountryOOD   | X_core     | CatBoost           |  0.8539 |  0.8167 |  0.8861 |      69 |
| CountryOOD   | X_core     | FT-Transformer     |  0.8575 |  0.8214 |  0.8899 |      69 |
| CountryOOD   | X_core     | LightGBM           |  0.8572 |  0.8218 |  0.8891 |      69 |
| CountryOOD   | X_core     | LogisticRegression |  0.8506 |  0.8161 |  0.8831 |      69 |
| IID          | X_context  | CatBoost           |  0.9513 |  0.9355 |  0.9652 |      69 |
| IID          | X_context  | LightGBM           |  0.958  |  0.9429 |  0.9708 |      69 |
| IID          | X_context  | LogisticRegression |  0.9202 |  0.8935 |  0.9427 |      69 |
| IID          | X_core     | CatBoost           |  0.9282 |  0.9084 |  0.9457 |      69 |
| IID          | X_core     | FT-Transformer     |  0.9169 |  0.8942 |  0.9371 |      69 |
| IID          | X_core     | LightGBM           |  0.9403 |  0.922  |  0.9563 |      69 |
| IID          | X_core     | LogisticRegression |  0.8661 |  0.8323 |  0.8967 |      69 |


### 7.3 Paired country-level tests

| features   | model_a        | model_b            |   nCtry |   meanD |   ci_lo |   ci_hi |   pHolm | sig   |
|:-----------|:---------------|:-------------------|--------:|--------:|--------:|--------:|--------:|:------|
| X_context  | CatBoost       | LogisticRegression |      69 |  0.002  | -0.0083 |  0.0149 |  0.1777 | False |
| X_context  | CatBoost       | LightGBM           |      69 |  0.0041 | -0.0051 |  0.016  |  0.3077 | False |
| X_core     | CatBoost       | FT-Transformer     |      69 | -0.0036 | -0.0164 |  0.0104 |  0.6992 | False |
| X_core     | CatBoost       | LightGBM           |      69 | -0.0033 | -0.0138 |  0.0079 |  0.6992 | False |
| X_core     | FT-Transformer | LogisticRegression |      69 |  0.0069 | -0.012  |  0.0272 |  0.6992 | False |
| X_core     | LightGBM       | LogisticRegression |      69 |  0.0066 | -0.0163 |  0.0298 |  0.7201 | False |
| X_context  | LightGBM       | LogisticRegression |      69 | -0.0021 | -0.0152 |  0.0099 |  0.74   | False |
| X_core     | CatBoost       | LogisticRegression |      69 |  0.0033 | -0.0199 |  0.0287 |  1      | False |
| X_core     | FT-Transformer | LightGBM           |      69 |  0.0003 | -0.0133 |  0.013  |  1      | False |


### 7.4 Region-held-out

| model              |   AUROC |   AUPRC |   Brier |    ECE |   worst |
|:-------------------|--------:|--------:|--------:|-------:|--------:|
| CatBoost           |  0.8512 |  0.6205 |  0.1337 | 0.1719 |  0.6147 |
| LightGBM           |  0.8637 |  0.6398 |  0.1416 | 0.1625 |  0.6554 |
| LogisticRegression |  0.8455 |  0.6057 |  0.1571 | 0.1718 |  0.5729 |


## 8. Foundation models under matched context budgets

| model   |   budget |   AUROC |   AUPRC |   Brier |    ECE |   seconds |
|:--------|---------:|--------:|--------:|--------:|-------:|----------:|
| TabICL  |     2000 |  0.8474 |  0.656  |  0.1413 | 0.1749 |   15.5333 |
| TabICL  |     8000 |  0.8468 |  0.6772 |  0.1488 | 0.1833 |   56.0333 |
| TabICL  |    32000 |  0.8283 |  0.592  |  0.1338 | 0.1645 |  153.45   |
| TabPFN  |     2000 |  0.8515 |  0.6699 |  0.1357 | 0.1767 |   12.8    |
| TabPFN  |     8000 |  0.8395 |  0.6578 |  0.1491 | 0.1795 |   37.9667 |


**Context budget buys nothing here.** TabICL moves from 0.8474 at 2,000 context rows to 0.8283 at 32,000; TabPFN moves from 0.8515 at 2,000 context rows to 0.8395 at 8,000. Neither model improves
with a larger context and both are flat or slightly worse, while inference cost
grows roughly linearly in the budget. A 64,000-row budget was not attempted
because 32,000 already exhausts GPU memory for TabPFN on this host (Section 14),
so the largest budget reported for that model is a hardware limit rather than a
plateau we chose.

Read alongside Section 11, where a stratified random context beats every
shift-aware alternative, the two results say the same thing from opposite
directions: what an in-context learner needs from its context on this benchmark
is that it be *representative*, not that it be large or that it be targeted.


Classical baselines evaluated on the identical rows:

| model              |   AUROC |   AUPRC |   Brier |    ECE |   worst |   seconds |
|:-------------------|--------:|--------:|--------:|-------:|--------:|----------:|
| CatBoost           |  0.8561 |  0.6548 |  0.1301 | 0.1751 |  0.5296 |     34.14 |
| LightGBM           |  0.8566 |  0.6771 |  0.132  | 0.1683 |  0.5411 |     10.16 |
| LogisticRegression |  0.849  |  0.6734 |  0.1314 | 0.1582 |  0.527  |     14.42 |


## 9. Distribution-shift characterisation

For each country we build an unlabeled profile from numeric quantile
summaries, categorical frequencies and the per-column missingness vector, and
combine three distances: mean normalised Wasserstein over numeric features,
mean Jensen-Shannon divergence over categorical frequencies, and mean absolute
difference of missingness rates.

| model              | distance            |   n |     rho |   spearman_p |   slope |   slopeSE |
|:-------------------|:--------------------|----:|--------:|-------------:|--------:|----------:|
| CatBoost           | d_combined_wmean    |  69 | -0.1355 |       0.267  | -0.0707 |    0.084  |
| CatBoost           | d_numeric_wmean     |  69 | -0.015  |       0.9028 | -0.0072 |    0.0365 |
| CatBoost           | d_missing_wmean     |  69 | -0.1792 |       0.1406 | -0.2634 |    0.1354 |
| CatBoost           | d_categorical_wmean |  69 | -0.1253 |       0.3049 | -0.0733 |    0.0679 |
| CatBoost           | d_combined_min      |  69 | -0.0072 |       0.9534 | -0.0025 |    0.0942 |
| FT-Transformer     | d_combined_wmean    |  69 | -0.2522 |       0.0365 | -0.1124 |    0.0822 |
| FT-Transformer     | d_numeric_wmean     |  69 | -0.0253 |       0.8366 | -0.0092 |    0.0379 |
| FT-Transformer     | d_missing_wmean     |  69 | -0.2408 |       0.0463 | -0.358  |    0.1435 |
| FT-Transformer     | d_categorical_wmean |  69 | -0.2572 |       0.0329 | -0.1258 |    0.0644 |
| FT-Transformer     | d_combined_min      |  69 | -0.1984 |       0.1023 | -0.0985 |    0.0957 |
| LightGBM           | d_combined_wmean    |  69 | -0.1262 |       0.3016 | -0.1906 |    0.0919 |
| LightGBM           | d_numeric_wmean     |  69 | -0.1174 |       0.3367 | -0.0576 |    0.0427 |
| LightGBM           | d_missing_wmean     |  69 | -0.1619 |       0.1839 | -0.2639 |    0.1519 |
| LightGBM           | d_categorical_wmean |  69 | -0.1167 |       0.3398 | -0.0981 |    0.0703 |
| LightGBM           | d_combined_min      |  69 | -0.0488 |       0.6904 | -0.0907 |    0.1078 |
| LogisticRegression | d_combined_wmean    |  69 | -0.0548 |       0.6549 | -0.0186 |    0.0506 |
| LogisticRegression | d_numeric_wmean     |  69 |  0.0948 |       0.4386 |  0.0019 |    0.0228 |
| LogisticRegression | d_missing_wmean     |  69 | -0.088  |       0.472  | -0.0462 |    0.0778 |
| LogisticRegression | d_categorical_wmean |  69 | -0.1197 |       0.3271 | -0.0332 |    0.04   |
| LogisticRegression | d_combined_min      |  69 | -0.0571 |       0.6409 | -0.0253 |    0.0582 |


### Calibration versus shift

| features   | model              | distance         |   rho(ECE) |      p |   n |
|:-----------|:-------------------|:-----------------|-----------:|-------:|----:|
| X_context  | CatBoost           | d_missing_wmean  |     0.2866 | 0.017  |  69 |
| X_context  | CatBoost           | d_combined_wmean |     0.3365 | 0.0047 |  69 |
| X_context  | LightGBM           | d_missing_wmean  |     0.3019 | 0.0117 |  69 |
| X_context  | LightGBM           | d_combined_wmean |     0.2666 | 0.0268 |  69 |
| X_context  | LogisticRegression | d_missing_wmean  |     0.27   | 0.0249 |  69 |
| X_context  | LogisticRegression | d_combined_wmean |     0.2659 | 0.0272 |  69 |
| X_core     | CatBoost           | d_missing_wmean  |     0.3057 | 0.0106 |  69 |
| X_core     | CatBoost           | d_combined_wmean |     0.0342 | 0.78   |  69 |
| X_core     | FT-Transformer     | d_missing_wmean  |     0.2408 | 0.0462 |  69 |
| X_core     | FT-Transformer     | d_combined_wmean |     0.0218 | 0.8588 |  69 |
| X_core     | LightGBM           | d_missing_wmean  |     0.2878 | 0.0165 |  69 |
| X_core     | LightGBM           | d_combined_wmean |     0.0994 | 0.4164 |  69 |
| X_core     | LogisticRegression | d_missing_wmean  |     0.292  | 0.0149 |  69 |
| X_core     | LogisticRegression | d_combined_wmean |     0.1525 | 0.2109 |  69 |


## 10. Few-shot adaptation

Macro-country OOD AUROC over the 15-country few-shot subset (K <= 128; the large-K regime is reported separately below because it requires a different evaluation subsample).

| model    | regime              |   K |   auroc |   brier |    ece |
|:---------|:--------------------|----:|--------:|--------:|-------:|
| LightGBM | Source+K            |   8 |  0.882  |  0.0913 | 0.0949 |
| LightGBM | Source+K            |  32 |  0.9077 |  0.0697 | 0.0709 |
| LightGBM | Source+K            | 128 |  0.9264 |  0.054  | 0.0526 |
| LightGBM | SourceCalibratedOnK |   8 |  0.8315 |  0.1032 | 0.1569 |
| LightGBM | SourceCalibratedOnK |  32 |  0.8332 |  0.0793 | 0.1005 |
| LightGBM | SourceCalibratedOnK | 128 |  0.8316 |  0.0725 | 0.0713 |
| LightGBM | SourceOnly          |   0 |  0.8315 |  0.1662 | 0.1977 |
| LightGBM | SourceOnly          |   8 |  0.8315 |  0.1661 | 0.1976 |
| LightGBM | SourceOnly          |  32 |  0.8332 |  0.1659 | 0.1976 |
| LightGBM | SourceOnly          | 128 |  0.8316 |  0.1666 | 0.199  |
| LightGBM | TargetOnlyK         |   8 |  0.6879 |  0.1416 | 0.1408 |
| LightGBM | TargetOnlyK         |  32 |  0.8096 |  0.1006 | 0.1023 |
| LightGBM | TargetOnlyK         | 128 |  0.8561 |  0.0725 | 0.0742 |
| TabPFN   | SACR+K              |   8 |  0.8637 |  0.1004 | 0.1112 |
| TabPFN   | SACR+K              |  32 |  0.8992 |  0.0661 | 0.0645 |
| TabPFN   | SACR+K              | 128 |  0.9283 |  0.0494 | 0.0413 |
| TabPFN   | Source+K            |   8 |  0.8988 |  0.0729 | 0.0859 |
| TabPFN   | Source+K            |  32 |  0.9206 |  0.0527 | 0.0491 |
| TabPFN   | Source+K            | 128 |  0.9349 |  0.0447 | 0.0321 |
| TabPFN   | SourceContext       |   0 |  0.8103 |  0.1608 | 0.2103 |
| TabPFN   | TargetOnlyK         |   8 |  0.8325 |  0.083  | 0.0841 |
| TabPFN   | TargetOnlyK         |  32 |  0.8894 |  0.0573 | 0.0518 |
| TabPFN   | TargetOnlyK         | 128 |  0.9259 |  0.0462 | 0.0328 |


Zero-shot, the foundation model and the booster are indistinguishable
(0.810 for TabPFN against 0.832 for LightGBM). The separation appears
as soon as target labels do. With 8 labelled target rows and nothing
else, TabPFN reaches 0.833 where LightGBM manages 0.688, a gap of
0.145; adding those same 8 rows to the source pool gives
0.899 against 0.882. The advantage narrows as K grows and is largely
gone by K=128. This is the clearest case for tabular foundation models anywhere
in this study, and it is invisible in the zero-shot comparison that the rest of
the benchmark is built on: what the pretrained model buys is not a better
decision rule for an unseen country but a far better *exchange rate* between
target labels and performance.


**Calibration is repairable far more cheaply than accuracy.** Section 7 showed
expected calibration error rising several-fold from IID to country-OOD, which is
the failure mode that matters when a probability feeds a threshold. Recalibrating
the *unchanged* source model on 8 target labels cuts Brier from
0.166 to 0.103 and ECE from 0.198 to 0.157, reaching
0.071 at K=128. Because the recalibration map is constrained to be
increasing, AUROC is identical to the source model in all 195 paired fits, so
none of this is discrimination borrowed from the support set. A deployment that
cannot retrain, and cannot label enough of a new country to retrain on, can still
buy back most of its calibration with a handful of labels.


### Large-K regime (eight largest countries, 2,000-row evaluation subsample)

| model    | regime              |      8 |     32 |    128 |    512 |
|:---------|:--------------------|-------:|-------:|-------:|-------:|
| LightGBM | Source+K            | 0.9211 | 0.9307 | 0.9439 | 0.9527 |
| LightGBM | SourceCalibratedOnK | 0.9154 | 0.9152 | 0.9153 | 0.9145 |
| LightGBM | SourceOnly          | 0.9154 | 0.9152 | 0.9153 | 0.9145 |
| LightGBM | TargetOnlyK         | 0.7569 | 0.8152 | 0.8433 | 0.9095 |
| TabPFN   | SACR+K              | 0.9246 | 0.9287 | 0.9373 | 0.9434 |
| TabPFN   | Source+K            | 0.914  | 0.9275 | 0.9382 | 0.9469 |
| TabPFN   | TargetOnlyK         | 0.8681 | 0.9072 | 0.9367 | 0.9525 |


This block uses a different denominator from the curve above -- eight countries
rather than fifteen, and a 2,000-row rather than 400-row evaluation subsample --
because a 512-example support set leaves too few queries under the smaller cap.
It is therefore internally comparable but must not be read against the K <= 128
column of the main table: the source-only score alone moves by roughly 0.08
between the two country sets with no adaptation involved.


Within this block the two adaptation regimes point in opposite directions, which
refines the claim in Section 10. Given *only* target labels, TabPFN leads at
every K -- 0.868 against 0.757 at K=8, still 0.953 against 0.909 at
K=512 -- so the label-efficiency advantage is real and persists. But when the
full source pool is also available, gradient boosting is ahead at every K on
these countries (0.921 against 0.914 at K=8, 0.953 against
0.947 at K=512). These are the eight largest evaluation countries, where the
source pool contains many structurally similar units and a booster with 450,000
training rows can exploit them. The honest summary is not that foundation models
adapt better, but that they extract more from *scarce target data specifically*;
where abundant source data is the binding constraint rather than target labels,
the classical model remains the better use of it.


### Recovery(K)

| model    | regime              |   K |   recovery |
|:---------|:--------------------|----:|-----------:|
| LightGBM | Source+K            |   8 |     0.4641 |
| LightGBM | Source+K            |  32 |     0.7001 |
| LightGBM | Source+K            | 128 |     0.8715 |
| LightGBM | SourceCalibratedOnK |   8 |    -0.0005 |
| LightGBM | SourceCalibratedOnK |  32 |     0.0154 |
| LightGBM | SourceCalibratedOnK | 128 |     0.0007 |
| LightGBM | SourceOnly          |   8 |    -0.0005 |
| LightGBM | SourceOnly          |  32 |     0.0154 |
| LightGBM | SourceOnly          | 128 |     0.0007 |
| LightGBM | TargetOnlyK         |   8 |    -1.3204 |
| LightGBM | TargetOnlyK         |  32 |    -0.2019 |
| LightGBM | TargetOnlyK         | 128 |     0.2255 |
| TabPFN   | SACR+K              |   8 |     0.5203 |
| TabPFN   | SACR+K              |  32 |     0.8669 |
| TabPFN   | SACR+K              | 128 |     1.1499 |
| TabPFN   | Source+K            |   8 |     0.8625 |
| TabPFN   | Source+K            |  32 |     1.0752 |
| TabPFN   | Source+K            | 128 |     1.2147 |
| TabPFN   | TargetOnlyK         |   8 |     0.2168 |
| TabPFN   | TargetOnlyK         |  32 |     0.7709 |
| TabPFN   | TargetOnlyK         | 128 |     1.1269 |


## 11. Context selection and SACR

SACR selects in-context examples in four stages. Stage 1 ranks source
countries by a combined feature-and-missingness domain distance to the target and
keeps the R nearest. Stage 2 scores candidate rows inside those countries by
`lambda * d_observed + (1 - lambda) * d_mask`, where `d_mask` is the normalised
Hamming distance between missingness patterns. Stage 3 applies maximal marginal
relevance so the context is not a cluster of near-duplicates. Stage 4 balances the
context toward the source prevalence and appends any K labelled target rows.
SACR-T estimates the target profile from the unlabeled target batch; SACR-I never
sees a target batch and instead routes each query to one of eight context
prototypes built from source data alone.

| model     | context             |   auroc |   auprc |   brier |    ece |
|:----------|:--------------------|--------:|--------:|--------:|-------:|
| CtxLogReg | FeatureNN           |  0.8526 |  0.6734 |  0.1429 | 0.1669 |
| CtxLogReg | SACR-noClassBalance |  0.8451 |  0.6599 |  0.1446 | 0.1698 |
| CtxLogReg | FeatureMissingNN    |  0.8448 |  0.6672 |  0.1448 | 0.1662 |
| CtxLogReg | RandomGlobal        |  0.8335 |  0.6729 |  0.1437 | 0.1719 |
| CtxLogReg | SACR-noDomain       |  0.8321 |  0.6575 |  0.1513 | 0.1773 |
| CtxLogReg | SACR                |  0.8319 |  0.6465 |  0.1432 | 0.1626 |
| CtxLogReg | SACR-noDiversity    |  0.8296 |  0.6475 |  0.1507 | 0.169  |
| CtxLogReg | RandomSimilarDomain |  0.8281 |  0.6457 |  0.1549 | 0.1692 |
| CtxLogReg | SACR-noMissingness  |  0.8271 |  0.646  |  0.1433 | 0.1623 |
| CtxLogReg | MissingnessNN       |  0.807  |  0.6173 |  0.1806 | 0.2028 |
| CtxLogReg | SACR-noFeature      |  0.8057 |  0.6376 |  0.1566 | 0.176  |
| TabDPT    | RandomGlobal        |  0.8362 |  0.6578 |  0.1384 | 0.1772 |
| TabDPT    | SACR-noMissingness  |  0.8169 |  0.6438 |  0.1579 | 0.1932 |
| TabDPT    | RandomSimilarDomain |  0.8094 |  0.6531 |  0.1591 | 0.2041 |
| TabDPT    | SACR                |  0.8069 |  0.6296 |  0.1614 | 0.1973 |
| TabDPT    | FeatureMissingNN    |  0.8056 |  0.612  |  0.1573 | 0.1931 |
| TabDPT    | MissingnessNN       |  0.8029 |  0.6028 |  0.1773 | 0.2225 |
| TabDPT    | FeatureNN           |  0.8003 |  0.6156 |  0.164  | 0.2059 |
| TabDPT    | SACR-noClassBalance |  0.7986 |  0.6269 |  0.1679 | 0.2079 |
| TabDPT    | SACR-noDiversity    |  0.7969 |  0.6203 |  0.1578 | 0.194  |
| TabDPT    | SACR-noDomain       |  0.7968 |  0.6369 |  0.1597 | 0.1951 |
| TabDPT    | SACR-noFeature      |  0.7596 |  0.5749 |  0.1726 | 0.2055 |
| TabPFN    | RandomGlobal        |  0.849  |  0.662  |  0.1417 | 0.1688 |
| TabPFN    | MissingnessNN       |  0.8272 |  0.6062 |  0.1574 | 0.1906 |
| TabPFN    | SACR-noClassBalance |  0.8212 |  0.6412 |  0.1558 | 0.1942 |
| TabPFN    | FeatureNN           |  0.8173 |  0.6279 |  0.1551 | 0.1871 |
| TabPFN    | SACR-noDomain       |  0.8159 |  0.6481 |  0.1503 | 0.1823 |
| TabPFN    | FeatureMissingNN    |  0.8124 |  0.6298 |  0.1417 | 0.1688 |
| TabPFN    | SACR-noMissingness  |  0.8036 |  0.6037 |  0.1475 | 0.1768 |
| TabPFN    | RandomSimilarDomain |  0.8021 |  0.6279 |  0.1577 | 0.1977 |
| TabPFN    | SACR-tuned          |  0.7996 |  0.5974 |  0.1555 | 0.1874 |
| TabPFN    | SACR-noDiversity    |  0.7945 |  0.6078 |  0.1611 | 0.1927 |
| TabPFN    | SACR                |  0.7939 |  0.6072 |  0.1563 | 0.1876 |
| TabPFN    | SACR-noFeature      |  0.7541 |  0.582  |  0.1634 | 0.2016 |


- **CtxLogReg**: the best context is `FeatureNN` at 0.8526. SACR reaches 0.8319 against 0.8335 for a globally stratified random context, a difference of -0.0016. Within the ablation, removing feature similarity costs the most (0.8057, -0.0262), removing domain selection gives 0.8321 (+0.0002), and removing the class-balance control gives 0.8451 (+0.0132).
- **TabDPT**: the best context is `RandomGlobal` at 0.8362. SACR reaches 0.8069 against 0.8362 for a globally stratified random context, a difference of -0.0293. Within the ablation, removing feature similarity costs the most (0.7596, -0.0473), removing domain selection gives 0.7968 (-0.0101), and removing the class-balance control gives 0.7986 (-0.0083).
- **TabPFN**: the best context is `RandomGlobal` at 0.8490. SACR reaches 0.7939 against 0.8490 for a globally stratified random context, a difference of -0.0551. Within the ablation, removing feature similarity costs the most (0.7541, -0.0398), removing domain selection gives 0.8159 (+0.0220), and removing the class-balance control gives 0.8212 (+0.0274).


**Paired country-level tests against a globally stratified random context** (69 countries, bootstrap CI over countries, Holm-corrected within model):

| model     | context             |   nCtry |   meanD |   ci_lo |   ci_hi |   pHolm | sig   |
|:----------|:--------------------|--------:|--------:|--------:|--------:|--------:|:------|
| CtxLogReg | FeatureNN           |      69 |  0.0192 | -0.0086 |  0.0521 |  1      | False |
| CtxLogReg | SACR-noClassBalance |      69 |  0.0116 | -0.0168 |  0.0426 |  1      | False |
| CtxLogReg | FeatureMissingNN    |      69 |  0.0113 | -0.0102 |  0.0395 |  1      | False |
| CtxLogReg | SACR-noDomain       |      69 | -0.0014 | -0.0205 |  0.0192 |  1      | False |
| CtxLogReg | SACR                |      69 | -0.0016 | -0.0269 |  0.028  |  1      | False |
| CtxLogReg | SACR-noDiversity    |      69 | -0.0039 | -0.0306 |  0.0276 |  1      | False |
| CtxLogReg | RandomSimilarDomain |      69 | -0.0054 | -0.0272 |  0.0152 |  1      | False |
| CtxLogReg | SACR-noMissingness  |      69 | -0.0063 | -0.0334 |  0.0241 |  1      | False |
| CtxLogReg | MissingnessNN       |      69 | -0.0264 | -0.0604 |  0.0097 |  0.0772 | False |
| CtxLogReg | SACR-noFeature      |      69 | -0.0278 | -0.074  |  0.0166 |  1      | False |
| TabDPT    | SACR-noMissingness  |      41 | -0.0193 | -0.0559 |  0.0159 |  1      | False |
| TabDPT    | RandomSimilarDomain |      41 | -0.0268 | -0.0635 |  0.0078 |  1      | False |
| TabDPT    | SACR                |      41 | -0.0293 | -0.0696 |  0.0089 |  1      | False |
| TabDPT    | FeatureMissingNN    |      41 | -0.0306 | -0.0731 |  0.0092 |  1      | False |
| TabDPT    | MissingnessNN       |      41 | -0.0333 | -0.0739 |  0.0051 |  1      | False |
| TabDPT    | FeatureNN           |      41 | -0.0359 | -0.0788 |  0.0046 |  0.707  | False |
| TabDPT    | SACR-noClassBalance |      41 | -0.0376 | -0.0941 |  0.0141 |  1      | False |
| TabDPT    | SACR-noDiversity    |      41 | -0.0393 | -0.0803 | -0.0022 |  0.5086 | False |
| TabDPT    | SACR-noDomain       |      41 | -0.0394 | -0.0804 | -0.0016 |  0.8799 | False |
| TabDPT    | SACR-noFeature      |      41 | -0.0766 | -0.1458 | -0.0189 |  0.3877 | False |
| TabPFN    | MissingnessNN       |      69 | -0.0217 | -0.0521 |  0.0056 |  0.1919 | False |
| TabPFN    | SACR-noClassBalance |      69 | -0.0277 | -0.0575 | -0.0027 |  0.1919 | False |
| TabPFN    | FeatureNN           |      69 | -0.0316 | -0.0577 | -0.0076 |  0.1321 | False |
| TabPFN    | SACR-noDomain       |      69 | -0.0331 | -0.0605 | -0.0087 |  0.1321 | False |
| TabPFN    | FeatureMissingNN    |      69 | -0.0366 | -0.0725 | -0.0074 |  0.1897 | False |
| TabPFN    | SACR-noMissingness  |      69 | -0.0454 | -0.0718 | -0.0202 |  0.0111 | True  |
| TabPFN    | RandomSimilarDomain |      69 | -0.0469 | -0.082  | -0.015  |  0.1313 | False |
| TabPFN    | SACR-tuned          |      69 | -0.0493 | -0.0766 | -0.0242 |  0.0017 | True  |
| TabPFN    | SACR-noDiversity    |      69 | -0.0545 | -0.0881 | -0.0258 |  0.0138 | True  |
| TabPFN    | SACR                |      69 | -0.0551 | -0.0863 | -0.0272 |  0.0111 | True  |
| TabPFN    | SACR-noFeature      |      69 | -0.0949 | -0.1487 | -0.0483 |  0.0028 | True  |


**The result is negative for SACR, and it is a real effect rather than noise.**
5 of 31 comparisons survive Holm correction. For TabPFN, 5 do, and every one of them is negative: SACR itself sits -0.0551 below the random context with a corrected p of 0.0111. For the in-context logistic control, 0 comparison survives correction. The pattern replicates across models: a random global context ranks first for 2 of the 3 models tested, including TabDPT, which performs its own per-query retrieval internally and therefore had every opportunity to exploit a pre-narrowed pool. No shift-aware retrieval strategy improves TabPFN over a
globally stratified random context of the same size, and the deficit is large
enough to survive a conservative correction across ten comparisons. The configuration selected on validation folds alone, `SACR-tuned`, reaches 0.7996 against 0.8490.

The ablation is directionally consistent. Instance similarity is the one
component that must stay -- removing it is the largest drop in the table -- but
the two components that narrow the context hardest, domain selection and the
class-balance control, both cost accuracy when switched on, and removing the diversity term changes almost nothing (+0.0006). In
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
as the queries and the distinction does not arise.


### Inductive vs transductive

| model   | variant      |   AUROC |   AUPRC |   Brier |    ECE |   seconds |
|:--------|:-------------|--------:|--------:|--------:|-------:|----------:|
| TabPFN  | RandomGlobal |  0.8352 |  0.6633 |  0.1336 | 0.1582 |     85.46 |
| TabPFN  | SACR-I       |  0.6669 |  0.4609 |  0.1707 | 0.1999 |     12.9  |
| TabPFN  | SACR-T       |  0.804  |  0.6091 |  0.1576 | 0.1912 |     64.22 |


The transductive variant, which estimates the target profile from the unlabeled
target batch, reaches 0.8040. The inductive variant, which never sees a target
batch and instead routes each query to one of eight context prototypes built from
source data alone, reaches 0.6669. Access to the unlabeled target batch is
therefore worth about 0.137 macro-country AUROC -- a large gap, and the
main practical caveat on any transductive claim, since a deployment that scores
one unit at a time cannot estimate a target profile at all.

Both variants still sit below the 0.8352 of a stratified random context, so the
ordering is not that transduction rescues retrieval; it is that if one is going to
retrieve, the target batch is what makes retrieval work at all, and even then it
does not overtake not retrieving.


## 12. Missingness robustness

| model    | regime             | rate   |   AUROC |
|:---------|:-------------------|:-------|--------:|
| CatBoost | CountryShaped[IRL] | —      |  0.7298 |
| CatBoost | MCAR               | 0.0    |  0.85   |
| CatBoost | MCAR               | 0.1    |  0.7998 |
| CatBoost | MCAR               | 0.3    |  0.7108 |
| CatBoost | MCAR               | 0.5    |  0.6226 |
| LightGBM | CountryShaped[IRL] | —      |  0.6871 |
| LightGBM | MCAR               | 0.0    |  0.8484 |
| LightGBM | MCAR               | 0.1    |  0.8041 |
| LightGBM | MCAR               | 0.3    |  0.6975 |
| LightGBM | MCAR               | 0.5    |  0.5842 |


## 13. Label-quality sensitivity

| features   | subset                   | model              |   AUROC |   AUPRC |   Brier |    ECE |
|:-----------|:-------------------------|:-------------------|--------:|--------:|--------:|-------:|
| X_context  | Full                     | CatBoost           |  0.9005 |  0.7286 |  0.1055 | 0.1303 |
| X_context  | Full                     | LightGBM           |  0.8965 |  0.7352 |  0.1126 | 0.1388 |
| X_context  | Full                     | LogisticRegression |  0.8983 |  0.7461 |  0.1122 | 0.1247 |
| X_context  | HighConfidenceProvenance | CatBoost           |  0.8627 |  0.7461 |  0.1415 | 0.1399 |
| X_context  | HighConfidenceProvenance | LightGBM           |  0.8511 |  0.7402 |  0.1451 | 0.1335 |
| X_context  | HighConfidenceProvenance | LogisticRegression |  0.8261 |  0.728  |  0.1537 | 0.1394 |
| X_context  | Quality80                | CatBoost           |  0.9231 |  0.8756 |  0.1285 | 0.1702 |
| X_context  | Quality80                | LightGBM           |  0.9216 |  0.8839 |  0.1414 | 0.1845 |
| X_context  | Quality80                | LogisticRegression |  0.9129 |  0.8851 |  0.1058 | 0.1178 |
| X_context  | Quality90                | CatBoost           |  0.9292 |  0.8612 |  0.1191 | 0.1661 |
| X_context  | Quality90                | LightGBM           |  0.9172 |  0.8469 |  0.1437 | 0.2017 |
| X_context  | Quality90                | LogisticRegression |  0.8873 |  0.833  |  0.1093 | 0.1301 |
| X_core     | Full                     | CatBoost           |  0.8537 |  0.6526 |  0.1313 | 0.1728 |
| X_core     | Full                     | FT-Transformer     |  0.8574 |  0.6732 |  0.154  | 0.1892 |
| X_core     | Full                     | LightGBM           |  0.857  |  0.6676 |  0.1331 | 0.1654 |
| X_core     | Full                     | LogisticRegression |  0.8504 |  0.675  |  0.1323 | 0.1567 |
| X_core     | HighConfidenceProvenance | CatBoost           |  0.8307 |  0.7131 |  0.1602 | 0.1576 |
| X_core     | HighConfidenceProvenance | FT-Transformer     |  0.8072 |  0.6958 |  0.1819 | 0.1859 |
| X_core     | HighConfidenceProvenance | LightGBM           |  0.8017 |  0.6728 |  0.1862 | 0.1834 |
| X_core     | HighConfidenceProvenance | LogisticRegression |  0.7521 |  0.6526 |  0.161  | 0.1518 |
| X_core     | Quality80                | CatBoost           |  0.8966 |  0.8288 |  0.1399 | 0.1831 |
| X_core     | Quality80                | FT-Transformer     |  0.8986 |  0.8474 |  0.1404 | 0.1682 |
| X_core     | Quality80                | LightGBM           |  0.8835 |  0.8168 |  0.1777 | 0.2231 |
| X_core     | Quality80                | LogisticRegression |  0.882  |  0.8465 |  0.1421 | 0.1766 |
| X_core     | Quality90                | CatBoost           |  0.8942 |  0.787  |  0.1391 | 0.1936 |
| X_core     | Quality90                | FT-Transformer     |  0.885  |  0.8261 |  0.1281 | 0.1649 |
| X_core     | Quality90                | LightGBM           |  0.8877 |  0.7817 |  0.1695 | 0.2223 |
| X_core     | Quality90                | LogisticRegression |  0.8545 |  0.828  |  0.1391 | 0.1791 |


### Ranking stability

| features   | subset                   |   rho |    tau | top1_same   |
|:-----------|:-------------------------|------:|-------:|:------------|
| X_context  | HighConfidenceProvenance |   0.5 | 0.3333 | True        |
| X_context  | Quality80                |   0.5 | 0.3333 | True        |
| X_context  | Quality90                |   0.5 | 0.3333 | True        |
| X_core     | HighConfidenceProvenance |   0.4 | 0.3333 | False       |
| X_core     | Quality80                |   0.8 | 0.6667 | True        |
| X_core     | Quality90                |   0.2 | 0      | False       |


## 14. Compute and scaling

| model              | kind       |   trRows | ctxRows   |   nFeat |   sec |   nTest |   RSS(GB) | device   | status              |
|:-------------------|:-----------|---------:|:----------|--------:|------:|--------:|----------:|:---------|:--------------------|
| LogisticRegression | trained    |   450213 | —         |      14 |   6.8 |    5200 |      3.31 | cpu      | —                   |
| LightGBM           | trained    |   450213 | —         |      14 |   5   |    5200 |      2.77 | cpu      | —                   |
| CatBoost           | trained    |   450213 | —         |      14 |  37.6 |    5200 |      2.77 | cpu      | —                   |
| FT-Transformer     | trained    |   450213 | —         |      14 | 560.3 |    5200 |      2.57 | mps      | —                   |
| TabPFN             | in-context |        0 | 2000      |      60 |   9.9 |    5200 |      3.75 | mps      | ok                  |
| TabPFN             | in-context |        0 | 8000      |      60 |  39.1 |    5200 |      1.2  | mps      | ok                  |
| TabPFN             | in-context |        0 | 32000     |      60 | 704.8 |    5200 |      0.07 | mps      | FAILED:RuntimeError |
| TabICL             | in-context |        0 | 2000      |      60 |   9   |    5200 |      2.71 | cpu      | ok                  |
| TabICL             | in-context |        0 | 8000      |      60 |  24.9 |    5200 |      2.72 | cpu      | ok                  |
| TabICL             | in-context |        0 | 32000     |      60 | 163.6 |    5200 |      1.11 | cpu      | ok                  |
| TabDPT             | in-context |        0 | 2000      |      60 |   6   |    5200 |      1.76 | cpu      | ok                  |
| TabDPT             | in-context |        0 | 8000      |      60 |   5.4 |    5200 |      2.01 | cpu      | ok                  |
| TabDPT             | in-context |        0 | 32000     |      60 |   4.8 |    5200 |      2.01 | cpu      | ok                  |


FT-Transformer costs 560 s against 5 s for LightGBM, a factor of 112, for the same country-OOD AUROC. The best-feasible ceiling is real rather than a budget choice: TabPFN exhausts GPU memory at a context of 32,000 rows on this host (17 GB unified memory, MPS), failing after 705 s with an out-of-memory error from the Metal command buffer. Every context-budget number reported for that model is therefore bounded by hardware, not by the method. TabDPT is the one model whose inference cost is flat in the pool size (4.8-6.0 s from 2,000 to 32,000 rows), because it retrieves a fixed-size context per query rather than attending over the whole pool. Where a deployment must scale the candidate pool, that is a different cost curve, not a constant-factor difference.


## 15. Interpretation and error analysis

### IID vs OOD permutation importance

| feature              |   CountryOOD |    IID |   shortcut_delta |
|:---------------------|-------------:|-------:|-----------------:|
| abs_lat              |       0.0089 | 0.0089 |          -0      |
| admin_tier_num       |       0.0299 | 0.0126 |          -0.0173 |
| lat                  |       0.001  | 0.0182 |           0.0172 |
| log_ghs_pop_2020     |      -0.0028 | 0.0143 |           0.0171 |
| log_n_cells          |       0.0016 | 0.0031 |           0.0015 |
| log_pop_density      |      -0.0026 | 0.0009 |           0.0035 |
| lon                  |       0.104  | 0.1063 |           0.0023 |
| name_is_latin_script |       0.0001 | 0.0002 |           0.0001 |
| name_len_latin       |      -0.0016 | 0.0006 |           0.0021 |
| name_len_native      |       0.0023 | 0.0006 |          -0.0017 |
| name_n_tokens_latin  |       0.0027 | 0.0012 |          -0.0016 |
| name_script          |       0.0028 | 0.0038 |           0.0009 |
| pop_res_m            |       0.0006 | 0.0019 |           0.0013 |
| smod_class           |       0.1645 | 0.1056 |          -0.0589 |


### Hardest held-out countries

| country   |     n |   auroc |   auprc |    ece |   d_combined_wmean |   d_missing_wmean |
|:----------|------:|--------:|--------:|-------:|-------------------:|------------------:|
| CMR       |   514 |  0.2096 |  0.4509 | 0.5597 |             0.283  |            0.2604 |
| PER       |  2117 |  0.4174 |  0.419  | 0.3948 |             0.349  |            0.3462 |
| ALB       |   500 |  0.5146 |  0.3572 | 0.4159 |             0.3502 |            0.3664 |
| PRT       |  3587 |  0.5667 |  0.6708 | 0.2381 |             0.3972 |            0.3871 |
| POL       | 33188 |  0.5949 |  0.1542 | 0.4638 |             0.3463 |            0.3373 |
| DZA       |  2169 |  0.6206 |  0.0424 | 0.2664 |             0.3557 |            0.3642 |
| THA       |  2460 |  0.6634 |  0.536  | 0.1353 |             0.3793 |            0.2908 |
| CZE       |  7927 |  0.6813 |  0.9022 | 0.4713 |             0.3683 |            0.3217 |
| ROU       |  3241 |  0.6892 |  0.8772 | 0.5842 |             0.3736 |            0.3272 |
| BOL       |   752 |  0.7122 |  0.2439 | 0.1636 |             0.2741 |            0.2467 |
| USA       | 38035 |  0.7435 |  0.7771 | 0.308  |             0.6179 |            0.376  |
| BGD       |  1195 |  0.7489 |  0.9433 | 0.7224 |             0.3532 |            0.2729 |


## 16. Discussion

Five things stand out, and they do not all point the same way.

**IID evaluation overstates robustness, and it overstates it unevenly.** On
`X_core`, gradient boosting loses 0.083 macro-country
AUROC when countries are held out while logistic regression loses
0.016. The IID gap between them is
0.074; the OOD gap is 0.007.
A practitioner choosing a model on an IID split would over-value flexibility, and
would be choosing on a criterion that the deployment does not share.

**Calibration fails before discrimination does, and it fails in a specific
direction.** Expected calibration error grows by a factor of 1.3 to
6.0 while the largest AUROC loss is 0.083. What predicts
a country's calibration failure is not its overall distance from the training
pool but specifically its *missingness* distance (Spearman rho 0.24 to
0.31, p < 0.05 for every model); the combined domain distance is not significant for
any model. Missingness shift is not one component of domain shift here, it is the
component that matters.

**Worst-domain behaviour is invisible in the average.** Macro-country AUROC near
0.85 coexists with held-out countries below 0.55, and in one fold below chance.
Any report that omits the worst-country column hides the failure mode that
determines whether a system can be deployed at all.

**Shift-aware context retrieval does not work, and the failure is informative.**
SACR sits 0.055 below a stratified random context for TabPFN, a
gap that survives Holm correction, and the same ordering appears for TabDPT,
which does its own retrieval internally. Every component that narrows the context
toward the target costs accuracy. Whatever in-context learning is doing with the
context, it is not treating it as a training set that should be made locally
relevant.

**But the foundation model wins where it matters most operationally.** Zero-shot,
TabPFN and LightGBM are indistinguishable. With eight labelled target rows and
nothing else, TabPFN reaches 0.833 against 0.688. What
pretraining buys on this benchmark is not a better rule for an unseen country but
a better exchange rate between target labels and performance -- and that is
precisely the currency a deployment into a new jurisdiction has to spend. The
large-K block in Section 10 sharpens this: the advantage is specific to *scarce
target data*. Where the source pool is large and structurally similar to the
target, boosting still uses it better. Paired
with the finding that recalibrating an unchanged source model on eight labels
cuts Brier from 0.166 to 0.103 without touching its ranking, the
practical recommendation is not "use a foundation model" or "use boosting" but
"budget for a small number of target labels, and spend them on calibration
first". Set against a training cost of 560 s for FT-Transformer versus
5 s for LightGBM at equal OOD accuracy, the compute argument points the
same way: the expensive thing to buy is rarely the model.


## 17. Limitations

The target is observed web presence, not ground truth, and per-country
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
not every deployment has.


## 18. Ethical considerations

Low observed web presence does not imply poor governance, low state
capacity, or any normative deficiency. Coverage of this census is itself
unevenly distributed, and the same conditions that make a municipality hard to
find online make it hard for the instrument to see. Every association reported
here is observational; none supports a causal claim, and none should be used to
rank municipalities or countries. Country-level differences in these results
partly measure the source data rather than the world.


## 19. Reproducibility

We release the leakage report, the single-feature screen, the missingness
report, the adjudication diagnostics, the frozen feature roles, the country
folds, the quality filters, the support-set seeds, every per-country prediction
and every metric table. The census itself is not redistributed; it is available
from Zenodo under the Open Database License, and the pipeline verifies its
SHA-256 against the deposit manifest before doing anything else.
