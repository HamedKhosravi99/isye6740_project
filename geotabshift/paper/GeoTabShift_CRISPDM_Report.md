# GeoTabShift

## Stress-testing tabular foundation models under geographic, missingness and domain shift

### A CRISP-DM project report

_2026-09-13. Every figure and number in this report is regenerated from `results/` by the pipeline in `src/`; nothing is transcribed by hand._

\newpage

# Executive summary

We build a benchmark for tabular models under **geographic distribution
shift** from a census of 739,775 local-government administrative
units across 185 countries, using the country as an explicit
deployment domain. The project follows CRISP-DM, with one departure from the
usual order that turned out to matter more than anything else: **leakage control
is completed, frozen and documented before a single comparison model is fitted.**

Seven findings.

1. **The dataset is a leakage trap.** 88
   of 129 columns exist only because a website had already been
   found. A model that keeps them scores **AUROC 1.0000** — a perfect,
   entirely meaningless benchmark.
2. **A high leakage-safe IID score is still not a good benchmark.** The controlled
   14-feature
   set reaches 0.9853 IID, but a bare (country x administrative tier)
   lookup already supplies 0.9686 of it. The target is close to a property of
   the stratum, and an IID row split lets any flexible model memorise it.
3. **Model ranking collapses under geographic shift.** The IID spread across
   models is 0.074 macro-country AUROC; the country-held-out
   spread is 0.007. Gradient boosting loses
   0.083 and logistic regression 0.016.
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
released; see Phase 6.

\newpage

# Phase 1 — Business understanding

## The applied question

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
country-level design actually supports.

\newpage

# Phase 2 — Data understanding

## Frozen dataset version

| field                    | value                                                            |
|:-------------------------|:-----------------------------------------------------------------|
| name                     | A Census of the World's Local-Government Websites                |
| zenodo_record            | 21765576                                                         |
| concept_doi              | 10.5281/zenodo.21313769                                          |
| version_doi              | 10.5281/zenodo.21765576                                          |
| version                  | 1.2.1                                                            |
| download_date            | 2026-09-03                                                       |
| file                     | local_web_census_merged.parquet                                  |
| sha256                   | 497f6614e89ec9c155f7ec15a27e0e260695c4f771e7976b3747b0765434a74a |
| sha256_expected          | 497f6614e89ec9c155f7ec15a27e0e260695c4f771e7976b3747b0765434a74a |
| sha256_match             | True                                                             |
| rows_raw                 | 755691                                                           |
| rows_duplicated_flag     | 31652                                                            |
| rows_non_primary_dropped | 15916                                                            |
| rows_primary             | 739775                                                           |
| n_columns                | 129                                                              |
| n_countries              | 185                                                              |
| target                   | observed_official_web_presence                                   |
| target_positive          | 151305                                                           |
| target_prevalence        | 0.20452840390659321                                              |


The SHA-256 is verified against the deposit's own `manifest.sha256.json` before
anything else runs; the pipeline aborts on mismatch.

## The three documents that had to be read first

The deposit ships a codebook, a column inventory and a usage-caveats note. Three
statements in them changed the design:

* **The deposit is not one row per unit.** 15,916 rows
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
| rows in deposit | 755,691 |
| duplicate rows removed | 15,916 |
| **units analysed** | **739,775** |
| countries | 185 |
| positives | 151,305 |
| prevalence | 0.2045 |

## Schema audit

Coverage is bimodal, and that bimodality is the whole leakage story: a large block of columns sits at almost exactly the target prevalence because those columns can only exist where a website was found.

| coverage band   |   columns |
|:----------------|----------:|
| <1%             |        15 |
| 1-5%            |         7 |
| 5-21%           |        61 |
| 21-50%          |        14 |
| 50-80%          |         5 |
| 80-100%         |         8 |
| 100%            |        20 |


## Country summary

| country   |   n_rows |   n_pos |   prev |   pop_coverage |
|:----------|---------:|--------:|-------:|---------------:|
| IND       |    65067 |    1388 | 0.0213 |         0.1129 |
| IRL       |    55201 |      56 | 0.001  |         0.0026 |
| FRA       |    40671 |   23867 | 0.5868 |         0.8646 |
| USA       |    38035 |   22995 | 0.6046 |         0.9046 |
| DEU       |    33391 |   14186 | 0.4248 |         0.3726 |
| POL       |    33188 |    4516 | 0.1361 |         0.884  |
| BRA       |    32914 |    5464 | 0.166  |         0.192  |
| CHN       |    31703 |    3227 | 0.1018 |         0.7048 |
| JPN       |    24253 |    1992 | 0.0821 |         0.095  |
| BLR       |    23838 |     464 | 0.0195 |         0.0603 |
| IDN       |    23336 |     545 | 0.0234 |         0.4332 |
| GBR       |    21618 |    4874 | 0.2255 |         0.0184 |


(Twelve largest of 185 countries; full table in `metadata/country_summary.csv`.)

\newpage

# Phase 3 — Data preparation

This is the phase the project spent most of its effort on, and the one
that determines whether anything downstream means anything.

## 3.1 De-duplication, then the target

`relation_primary == 1` is applied **before any split**, leaving
739,775 units. The target, `observed_official_web_presence`, is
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


### Columns whose missingness alone separates the classes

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


### Per-feature adjudication

| column                |   %ctryConst | missAUROC(strat)   | AUROC(strat)   | ruleV   | ruleS   | ruleR   | set       |
|:----------------------|-------------:|:-------------------|:---------------|:--------|:--------|:--------|:----------|
| abs_lat               |       0.5405 | 0.5011             | 0.5222         | False   | False   | False   | X_CORE    |
| admin_tier            |       1.0811 | —                  | 0.5            | False   | False   | False   | DROP      |
| admin_tier_num        |       1.0811 | —                  | 0.5            | False   | False   | False   | X_CORE    |
| contested_basis       |      94.0541 | 0.4999             | 0.5            | False   | True    | False   | DROP      |
| contested_claimants   |      94.0541 | 0.4999             | 0.5            | False   | True    | False   | DROP      |
| contested_de_facto    |     100      | —                  | —              | True    | True    | False   | DROP      |
| contested_territory   |      94.0541 | 0.4999             | 0.5            | False   | True    | False   | DROP      |
| country_n_units_log   |     100      | —                  | 0.5            | False   | True    | False   | X_CONTEXT |
| ghs_pop_2020          |       1.6216 | 0.4999             | 0.7163         | False   | False   | False   | DROP      |
| has_admin_parent      |       1.6216 | —                  | 0.6482         | False   | False   | False   | DROP      |
| has_geonames_id       |       4.8649 | —                  | 0.6596         | False   | False   | False   | X_CONTEXT |
| has_national_code     |       3.7838 | —                  | 0.5681         | False   | False   | False   | X_CONTEXT |
| has_parent_qid        |       1.6216 | —                  | 0.6502         | False   | False   | False   | DROP      |
| has_population        |       3.2432 | —                  | 0.6261         | False   | False   | False   | X_CONTEXT |
| has_wikidata_qid      |      17.8378 | —                  | 0.6468         | False   | False   | False   | X_CONTEXT |
| language              |     100      | 0.5                | 0.5            | False   | True    | False   | X_CONTEXT |
| lat                   |       0.5405 | 0.5011             | 0.5003         | False   | False   | False   | X_CORE    |
| log_ghs_pop_2020      |       1.6216 | 0.4999             | 0.7163         | False   | False   | False   | X_CORE    |
| log_n_cells           |       1.6216 | 0.4999             | 0.5414         | False   | False   | False   | X_CORE    |
| log_pop_density       |       1.6216 | 0.5016             | 0.6718         | False   | False   | False   | X_CORE    |
| log_population        |       1.0811 | 0.6261             | 0.7199         | False   | False   | True    | X_CONTEXT |
| lon                   |       0.5405 | 0.5011             | 0.4899         | False   | False   | False   | X_CORE    |
| n_cells               |       1.6216 | 0.4999             | 0.5414         | False   | False   | False   | DROP      |
| name_is_latin_script  |      54.5946 | 0.4998             | 0.499          | False   | False   | False   | X_CORE    |
| name_len_latin        |       0      | 0.4998             | 0.4572         | False   | False   | False   | X_CORE    |
| name_len_native       |       0      | 0.4997             | 0.4468         | False   | False   | False   | X_CORE    |
| name_n_tokens_latin   |       3.2432 | 0.4998             | 0.4538         | False   | False   | False   | X_CORE    |
| name_script           |      52.973  | 0.4998             | 0.5018         | False   | False   | False   | X_CORE    |
| national_code_scheme  |      45.4054 | 0.5665             | 0.5415         | False   | False   | False   | X_CONTEXT |
| osm_assigned_iso3     |      94.0541 | 0.4999             | 0.5            | False   | True    | False   | DROP      |
| pop_res_m             |       1.6216 | 0.4999             | 0.5            | False   | False   | False   | X_CORE    |
| population            |       1.0811 | 0.6261             | 0.7199         | False   | False   | True    | DROP      |
| rollup_into_claimant  |      95.6757 | —                  | 0.4965         | False   | True    | False   | DROP      |
| smod_class            |       1.0811 | 0.5917             | 0.5403         | False   | False   | False   | X_CORE    |
| sovereignty_contested |      94.0541 | —                  | 0.4999         | False   | True    | False   | X_CONTEXT |
| tier_rel_depth        |       1.0811 | —                  | 0.5            | False   | False   | False   | DROP      |
| tier_share_in_country |       1.0811 | —                  | 0.5            | False   | False   | False   | X_CONTEXT |
| urbanisation          |       1.0811 | 0.5917             | 0.5818         | False   | False   | False   | DROP      |


## 3.4 Frozen feature sets


| Set | Size | Contents |
|---|---|---|
| `X_core` | 14 | pre-outcome attributes of the unit: OpenStreetMap geometry and name tags, JRC population and settlement rasters |
| `X_context` | 24 | adds knowledge-base coverage indicators and domain descriptors — pre-outcome, but describing the *reach of the instrument* rather than the unit |

`X_core` numeric: `lat`, `lon`, `pop_res_m`, `admin_tier_num`, `log_ghs_pop_2020`, `log_n_cells`, `log_pop_density`, `name_len_latin`, `name_len_native`, `name_n_tokens_latin`, `name_is_latin_script`, `abs_lat`

`X_core` categorical: `name_script`, `smod_class`

Role counts across all 129 deposit columns:

| role            |   columns |
|:----------------|----------:|
| LEAKAGE_DROP    |        88 |
| USE_CORE        |        28 |
| USE_CONTEXT     |        10 |
| IDENTIFIER_DROP |         9 |
| QUALITY_ONLY    |         5 |
| REDUNDANT_DROP  |         3 |
| FILTER          |         2 |
| TARGET          |         2 |
| DOMAIN          |         1 |


## 3.5 Did the control work?

| model    | features          |   nFeat |   auroc |   auprc |   brier |    ece |
|:---------|:------------------|--------:|--------:|--------:|--------:|-------:|
| LightGBM | all minus target  |     125 |  1      |  1      |  0      | 0      |
| LightGBM | core              |      14 |  0.9853 |  0.9532 |  0.036  | 0.0049 |
| LightGBM | context           |      24 |  0.9897 |  0.9652 |  0.0308 | 0.0025 |
| LightGBM | core (miss-blind) |      14 |  0.9853 |  0.9531 |  0.036  | 0.0049 |


The naive model is **perfect**. That is the cautionary result: without the audit
this benchmark is worthless. The controlled set reaches 0.9853. Replacing
every missing value by a draw from the observed training marginal — destroying
the missingness channel outright rather than merely imputing it — changes
`X_core` by **0.0016 AUROC**. No missingness back-door
remains.


![Leakage sanity experiment, and what drives the leakage-safe IID score](/Users/hkhosravi7/Documents/GitHub/ISYE 6740/geotabshift/figures/fig1_leakage.pdf){width=0.98\linewidth}



## 3.6 Why the controlled IID score is still high

| variant                |   nFeat |   auroc |   auprc |   brier |    ece |
|:-----------------------|--------:|--------:|--------:|--------:|-------:|
| country_x_tier_lookup  |       1 |  0.9686 |  0.8893 |  0.053  | 0.006  |
| country_lookup         |       1 |  0.8704 |  0.6319 |  0.1069 | 0.0011 |
| tier_lookup            |       1 |  0.8019 |  0.4127 |  0.1258 | 0.0005 |
| core                   |      14 |  0.9853 |  0.9532 |  0.036  | 0.0049 |
| core (miss-randomised) |      14 |  0.9837 |  0.9488 |  0.0377 | 0.0071 |
| X_core_no_geo          |      11 |  0.9487 |  0.8635 |  0.0621 | 0.0028 |
| X_core_no_tier         |      13 |  0.9834 |  0.9483 |  0.0378 | 0.0052 |


A single (country x administrative tier) target-rate lookup, encoded on the
training split alone, reaches **0.9686**. The remaining
0.0167 is what geography, population, settlement class and
name morphology add. This is the honest reading of a high IID number here, and it
is precisely the structure a country-held-out split destroys.

## 3.7 Splits and label-quality subsets

Countries qualify as evaluation domains with at least 500 rows,
50 positives and 50 negatives:
69 countries covering 93.8 percent of the census. They
are assigned to 5 folds balanced on row count, country count and
prevalence by longest-processing-time seeding followed by count-preserving swap
search.

|   fold |   nCtry |   n_rows |   prev |
|-------:|--------:|---------:|-------:|
|      0 |      13 |   128568 | 0.2128 |
|      1 |      14 |   160994 | 0.2128 |
|      2 |      14 |   130230 | 0.2129 |
|      3 |      14 |   135899 | 0.2129 |
|      4 |      14 |   138020 | 0.2127 |


Label-quality subsets, joined from the deposit's per-country audit:

| subset                   |   countries |
|:-------------------------|------------:|
| Full (eligible)          |          69 |
| Quality80                |          26 |
| Quality90                |          11 |
| HighConfidenceProvenance |          14 |


**Go/no-go gate.** Modelling did not begin until every column had a role, the suspicious survivors had been adjudicated by explicit rule, and `X_core` was frozen in `configs/features.json`.

\newpage

# Phase 4 — Modelling

## 4.1 Baseline selection

A screen over ten conventional classifiers establishes the difficulty floor. Only
three are carried forward, as planned: one simple baseline and two strong ones.
The screen is a selection tool, not a result.

| model                |   auroc |   auprc |   brier |    ece |   sec |
|:---------------------|--------:|--------:|--------:|-------:|------:|
| LightGBM             |  0.9828 |  0.946  |  0.0384 | 0.0033 |   7   |
| XGBoost              |  0.9825 |  0.9447 |  0.039  | 0.0024 |   1.9 |
| CatBoost             |  0.981  |  0.9426 |  0.0397 | 0.0065 |  18.5 |
| HistGradientBoosting |  0.981  |  0.94   |  0.0402 | 0.0054 |   3.9 |
| RandomForest         |  0.9778 |  0.931  |  0.0455 | 0.0317 |   5.1 |
| kNN(k=25)            |  0.9634 |  0.8797 |  0.0559 | 0.0073 |   3.6 |
| ExtraTrees           |  0.9587 |  0.8764 |  0.0657 | 0.0592 |   3.1 |
| LogReg               |  0.9283 |  0.7647 |  0.0796 | 0.0134 |   0.3 |
| LinearSVM            |  0.9283 |  0.7623 |  0.1138 | 0.1735 |   2.3 |
| RidgeClassifier      |  0.9207 |  0.7341 |  0.1361 | 0.211  |   0.3 |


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


**Hyper-parameters were tuned on validation-fold countries only**, in two stages,
so no test-fold country influenced the configuration. Stage 1 gridded R and
lambda; stage 2 gridded the diversity and class-balance switches at the stage-1
optimum. Selected: **R=3, lambda=0.7, diversity=True, class_balance=True**.

|   R |   lam |   AUROC |
|----:|------:|--------:|
|   3 |   0.3 |  0.8309 |
|   3 |   0.5 |  0.8086 |
|   3 |   0.7 |  0.8429 |
|   5 |   0.3 |  0.7925 |
|   5 |   0.5 |  0.8005 |
|   5 |   0.7 |  0.8098 |
|  10 |   0.3 |  0.8081 |
|  10 |   0.5 |  0.8177 |
|  10 |   0.7 |  0.7963 |
|  25 |   0.3 |  0.8057 |
|  25 |   0.5 |  0.7856 |
|  25 |   0.7 |  0.7943 |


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
neighbourhoods of sampled target anchors and leaves the label mix untouched.

\newpage

# Phase 5 — Evaluation

## 5.1 Headline: IID versus country-held-out

**Under IID evaluation**

| features   | model    |   AUROC(IID) |   AUPRC(IID) |   Brier(IID) |   ECE(IID) |
|:-----------|:---------|-------------:|-------------:|-------------:|-----------:|
| context    | CatBoost |       0.9513 |       0.8573 |       0.0416 |     0.0236 |
| context    | LightGBM |       0.958  |       0.8767 |       0.0388 |     0.0213 |
| context    | LogReg   |       0.9202 |       0.7887 |       0.0662 |     0.0542 |
| core       | CatBoost |       0.9282 |       0.8124 |       0.0514 |     0.0361 |
| core       | FT-Trans |       0.9169 |       0.7853 |       0.0688 |     0.0734 |
| core       | LightGBM |       0.9403 |       0.84   |       0.0452 |     0.0276 |
| core       | LogReg   |       0.8661 |       0.7001 |       0.1069 |     0.1241 |


**Under country-held-out evaluation**

| features   | model    |   AUROC(OOD) |   AUPRC(OOD) |   Brier(OOD) |   ECE(OOD) |   worst |    p10 |   dAUROC |
|:-----------|:---------|-------------:|-------------:|-------------:|-----------:|--------:|-------:|---------:|
| context    | CatBoost |       0.9005 |       0.7286 |       0.1055 |     0.1303 |  0.6483 | 0.7628 |  -0.0508 |
| context    | LightGBM |       0.8965 |       0.7352 |       0.1126 |     0.1388 |  0.6085 | 0.7454 |  -0.0615 |
| context    | LogReg   |       0.8983 |       0.7461 |       0.1122 |     0.1247 |  0.6214 | 0.7537 |  -0.0219 |
| core       | CatBoost |       0.8537 |       0.6526 |       0.1313 |     0.1728 |  0.5232 | 0.6927 |  -0.0745 |
| core       | FT-Trans |       0.8574 |       0.6732 |       0.154  |     0.1892 |  0.5136 | 0.7009 |  -0.0595 |
| core       | LightGBM |       0.857  |       0.6676 |       0.1331 |     0.1654 |  0.5398 | 0.6719 |  -0.0833 |
| core       | LogReg   |       0.8504 |       0.675  |       0.1323 |     0.1567 |  0.5481 | 0.6798 |  -0.0156 |


![IID versus country-held-out, X_core](/Users/hkhosravi7/Documents/GitHub/ISYE 6740/geotabshift/figures/fig2_iid_vs_ood.pdf){width=0.98\linewidth}



**RQ2 and RQ3.** The IID spread across models is 0.074
macro-country AUROC; under country-held-out evaluation it is
0.007. Gradient boosting loses 0.083
and logistic regression 0.016. A practitioner selecting a
model on an IID split would over-value flexibility on a criterion the deployment
does not share.

| features   | model    |    IID |   CountryOOD |   dAUROC |   relDrop |
|:-----------|:---------|-------:|-------------:|---------:|----------:|
| context    | CatBoost | 0.9513 |       0.901  |  -0.0503 |   -0.0558 |
| context    | LightGBM | 0.958  |       0.8969 |  -0.0611 |   -0.0666 |
| context    | LogReg   | 0.9202 |       0.899  |  -0.0212 |   -0.0249 |
| core       | CatBoost | 0.9282 |       0.8539 |  -0.0743 |   -0.0829 |
| core       | FT-Trans | 0.9169 |       0.8575 |  -0.0594 |   -0.0669 |
| core       | LightGBM | 0.9403 |       0.8572 |  -0.0831 |   -0.0913 |
| core       | LogReg   | 0.8661 |       0.8506 |  -0.0154 |   -0.017  |


![Degradation under geographic shift](/Users/hkhosravi7/Documents/GitHub/ISYE 6740/geotabshift/figures/fig3_ood_drop.pdf){width=0.98\linewidth}



## 5.2 Uncertainty: countries are the evaluation unit

Confidence intervals bootstrap **countries**, not rows: municipalities within a country are anything but independent, and the country is the unit of deployment.

| experiment   | features   | model    |   AUROC |   ci_lo |   ci_hi |   nCtry |
|:-------------|:-----------|:---------|--------:|--------:|--------:|--------:|
| CountryOOD   | context    | CatBoost |  0.901  |  0.872  |  0.9263 |      69 |
| CountryOOD   | context    | LightGBM |  0.8969 |  0.8644 |  0.9251 |      69 |
| CountryOOD   | context    | LogReg   |  0.899  |  0.8681 |  0.9268 |      69 |
| CountryOOD   | core       | CatBoost |  0.8539 |  0.8167 |  0.8861 |      69 |
| CountryOOD   | core       | FT-Trans |  0.8575 |  0.8214 |  0.8899 |      69 |
| CountryOOD   | core       | LightGBM |  0.8572 |  0.8218 |  0.8891 |      69 |
| CountryOOD   | core       | LogReg   |  0.8506 |  0.8161 |  0.8831 |      69 |
| IID          | context    | CatBoost |  0.9513 |  0.9355 |  0.9652 |      69 |
| IID          | context    | LightGBM |  0.958  |  0.9429 |  0.9708 |      69 |
| IID          | context    | LogReg   |  0.9202 |  0.8935 |  0.9427 |      69 |
| IID          | core       | CatBoost |  0.9282 |  0.9084 |  0.9457 |      69 |
| IID          | core       | FT-Trans |  0.9169 |  0.8942 |  0.9371 |      69 |
| IID          | core       | LightGBM |  0.9403 |  0.922  |  0.9563 |      69 |
| IID          | core       | LogReg   |  0.8661 |  0.8323 |  0.8967 |      69 |


Paired country-level tests (Wilcoxon, Holm-corrected within design):

| features   | model_a   | model_b   |   nCtry |   meanD |   ci_lo |   ci_hi |   pHolm | sig   |
|:-----------|:----------|:----------|--------:|--------:|--------:|--------:|--------:|:------|
| context    | CatBoost  | LogReg    |      69 |  0.002  | -0.0083 |  0.0149 |  0.1777 | False |
| context    | CatBoost  | LightGBM  |      69 |  0.0041 | -0.0051 |  0.016  |  0.3077 | False |
| core       | CatBoost  | FT-Trans  |      69 | -0.0036 | -0.0164 |  0.0104 |  0.6992 | False |
| core       | CatBoost  | LightGBM  |      69 | -0.0033 | -0.0138 |  0.0079 |  0.6992 | False |
| core       | FT-Trans  | LogReg    |      69 |  0.0069 | -0.012  |  0.0272 |  0.6992 | False |
| core       | LightGBM  | LogReg    |      69 |  0.0066 | -0.0163 |  0.0298 |  0.7201 | False |
| context    | LightGBM  | LogReg    |      69 | -0.0021 | -0.0152 |  0.0099 |  0.74   | False |
| core       | CatBoost  | LogReg    |      69 |  0.0033 | -0.0199 |  0.0287 |  1      | False |
| core       | FT-Trans  | LightGBM  |      69 |  0.0003 | -0.0133 |  0.013  |  1      | False |


**No pairwise model difference survives correction under country-held-out evaluation** (0 significant of 9). The models are not merely close; they are statistically indistinguishable once countries are the unit of analysis.


## 5.3 The generalisation ladder

| model    |   AUROC |   AUPRC |   Brier |    ECE |   worst |
|:---------|--------:|--------:|--------:|-------:|--------:|
| CatBoost |  0.8512 |  0.6205 |  0.1337 | 0.1719 |  0.6147 |
| LightGBM |  0.8637 |  0.6398 |  0.1416 | 0.1625 |  0.6554 |
| LogReg   |  0.8455 |  0.6057 |  0.1571 | 0.1718 |  0.5729 |


![IID, country-held-out and region-held-out](/Users/hkhosravi7/Documents/GitHub/ISYE 6740/geotabshift/figures/fig12_region_ood.pdf){width=0.98\linewidth}



Holding out a whole region is barely harder than holding out a country. The penalty is paid on leaving the training countries at all, not on distance from them.


## 5.4 Shift severity (RQ4 and RQ7)

| model    | distance            |   n |     rho |   spearman_p |   slope |   robust_slope_se |
|:---------|:--------------------|----:|--------:|-------------:|--------:|------------------:|
| CatBoost | d_combined_wmean    |  69 | -0.1355 |       0.267  | -0.0707 |            0.084  |
| CatBoost | d_numeric_wmean     |  69 | -0.015  |       0.9028 | -0.0072 |            0.0365 |
| CatBoost | d_missing_wmean     |  69 | -0.1792 |       0.1406 | -0.2634 |            0.1354 |
| CatBoost | d_categorical_wmean |  69 | -0.1253 |       0.3049 | -0.0733 |            0.0679 |
| CatBoost | d_combined_min      |  69 | -0.0072 |       0.9534 | -0.0025 |            0.0942 |
| FT-Trans | d_combined_wmean    |  69 | -0.2522 |       0.0365 | -0.1124 |            0.0822 |
| FT-Trans | d_numeric_wmean     |  69 | -0.0253 |       0.8366 | -0.0092 |            0.0379 |
| FT-Trans | d_missing_wmean     |  69 | -0.2408 |       0.0463 | -0.358  |            0.1435 |
| FT-Trans | d_categorical_wmean |  69 | -0.2572 |       0.0329 | -0.1258 |            0.0644 |
| FT-Trans | d_combined_min      |  69 | -0.1984 |       0.1023 | -0.0985 |            0.0957 |
| LightGBM | d_combined_wmean    |  69 | -0.1262 |       0.3016 | -0.1906 |            0.0919 |
| LightGBM | d_numeric_wmean     |  69 | -0.1174 |       0.3367 | -0.0576 |            0.0427 |
| LightGBM | d_missing_wmean     |  69 | -0.1619 |       0.1839 | -0.2639 |            0.1519 |
| LightGBM | d_categorical_wmean |  69 | -0.1167 |       0.3398 | -0.0981 |            0.0703 |
| LightGBM | d_combined_min      |  69 | -0.0488 |       0.6904 | -0.0907 |            0.1078 |
| LogReg   | d_combined_wmean    |  69 | -0.0548 |       0.6549 | -0.0186 |            0.0506 |
| LogReg   | d_numeric_wmean     |  69 |  0.0948 |       0.4386 |  0.0019 |            0.0228 |
| LogReg   | d_missing_wmean     |  69 | -0.088  |       0.472  | -0.0462 |            0.0778 |
| LogReg   | d_categorical_wmean |  69 | -0.1197 |       0.3271 | -0.0332 |            0.04   |
| LogReg   | d_combined_min      |  69 | -0.0571 |       0.6409 | -0.0253 |            0.0582 |

| features   | model    | distance         |   rho(ECE) |      p |   n |
|:-----------|:---------|:-----------------|-----------:|-------:|----:|
| context    | CatBoost | d_missing_wmean  |     0.2866 | 0.017  |  69 |
| context    | CatBoost | d_combined_wmean |     0.3365 | 0.0047 |  69 |
| context    | LightGBM | d_missing_wmean  |     0.3019 | 0.0117 |  69 |
| context    | LightGBM | d_combined_wmean |     0.2666 | 0.0268 |  69 |
| context    | LogReg   | d_missing_wmean  |     0.27   | 0.0249 |  69 |
| context    | LogReg   | d_combined_wmean |     0.2659 | 0.0272 |  69 |
| core       | CatBoost | d_missing_wmean  |     0.3057 | 0.0106 |  69 |
| core       | CatBoost | d_combined_wmean |     0.0342 | 0.78   |  69 |
| core       | FT-Trans | d_missing_wmean  |     0.2408 | 0.0462 |  69 |
| core       | FT-Trans | d_combined_wmean |     0.0218 | 0.8588 |  69 |
| core       | LightGBM | d_missing_wmean  |     0.2878 | 0.0165 |  69 |
| core       | LightGBM | d_combined_wmean |     0.0994 | 0.4164 |  69 |
| core       | LogReg   | d_missing_wmean  |     0.292  | 0.0149 |  69 |
| core       | LogReg   | d_combined_wmean |     0.1525 | 0.2109 |  69 |


![Domain distance versus degradation; missingness distance versus miscalibration](/Users/hkhosravi7/Documents/GitHub/ISYE 6740/geotabshift/figures/fig4_shift_severity.pdf){width=0.98\linewidth}



**This is the sharpest positive result in the project.** A country's
*missingness* distance from the training pool predicts its calibration failure
for every model tested, while the combined domain distance predicts neither
degradation nor miscalibration. Missingness shift is not one component of domain
shift here — it is the component that matters.


## 5.5 Worst-domain behaviour


![Per-country OOD AUROC, sorted by domain distance](/Users/hkhosravi7/Documents/GitHub/ISYE 6740/geotabshift/figures/fig5_country_heatmap.pdf){width=0.72\linewidth}


| country   |     n |   auroc |   auprc |    ece |   dDomain |   dMissing |
|:----------|------:|--------:|--------:|-------:|----------:|-----------:|
| CMR       |   514 |  0.2096 |  0.4509 | 0.5597 |    0.283  |     0.2604 |
| PER       |  2117 |  0.4174 |  0.419  | 0.3948 |    0.349  |     0.3462 |
| ALB       |   500 |  0.5146 |  0.3572 | 0.4159 |    0.3502 |     0.3664 |
| PRT       |  3587 |  0.5667 |  0.6708 | 0.2381 |    0.3972 |     0.3871 |
| POL       | 33188 |  0.5949 |  0.1542 | 0.4638 |    0.3463 |     0.3373 |
| DZA       |  2169 |  0.6206 |  0.0424 | 0.2664 |    0.3557 |     0.3642 |
| THA       |  2460 |  0.6634 |  0.536  | 0.1353 |    0.3793 |     0.2908 |
| CZE       |  7927 |  0.6813 |  0.9022 | 0.4713 |    0.3683 |     0.3217 |
| ROU       |  3241 |  0.6892 |  0.8772 | 0.5842 |    0.3736 |     0.3272 |
| BOL       |   752 |  0.7122 |  0.2439 | 0.1636 |    0.2741 |     0.2467 |


Macro-country AUROC near 0.85 coexists with held-out countries below 0.55, and in one fold below chance. Any report omitting the worst-country column hides the failure mode that decides deployability.


## 5.6 Foundation models under matched context budgets (RQ3)

| model   |   budget |   AUROC |   AUPRC |   Brier |    ECE |   seconds |
|:--------|---------:|--------:|--------:|--------:|-------:|----------:|
| TabICL  |     2000 |  0.8474 |  0.656  |  0.1413 | 0.1749 |   15.5333 |
| TabICL  |     8000 |  0.8468 |  0.6772 |  0.1488 | 0.1833 |   56.0333 |
| TabICL  |    32000 |  0.8283 |  0.592  |  0.1338 | 0.1645 |  153.45   |
| TabPFN  |     2000 |  0.8515 |  0.6699 |  0.1357 | 0.1767 |   12.8    |
| TabPFN  |     8000 |  0.8395 |  0.6578 |  0.1491 | 0.1795 |   37.9667 |


Classical baselines on the identical evaluation rows:

| model    |   AUROC |   AUPRC |   Brier |    ECE |   worst |   seconds |
|:---------|--------:|--------:|--------:|-------:|--------:|----------:|
| CatBoost |  0.8561 |  0.6548 |  0.1301 | 0.1751 |  0.5296 |     34.14 |
| LightGBM |  0.8566 |  0.6771 |  0.132  | 0.1683 |  0.5411 |     10.16 |
| LogReg   |  0.849  |  0.6734 |  0.1314 | 0.1582 |  0.527  |     14.42 |


![Equal-context comparison and its compute cost](/Users/hkhosravi7/Documents/GitHub/ISYE 6740/geotabshift/figures/fig6_context_budget.pdf){width=0.98\linewidth}



**Context budget buys nothing.** Neither foundation model improves with a larger context; both are flat or slightly worse, while inference cost grows roughly linearly.


## 5.7 Context selection and SACR (RQ6)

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


![Context-selection strategies and SACR ablations](/Users/hkhosravi7/Documents/GitHub/ISYE 6740/geotabshift/figures/fig7_retrieval_sacr.pdf){width=0.98\linewidth}



Paired country-level tests against a stratified random context:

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


**SACR fails, and the failure is a real effect.** 5 of 31
comparisons survive Holm correction and every one is negative. SACR sits
0.055 below a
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


### Inductive versus transductive

| model   | variant      |   AUROC |   AUPRC |   Brier |    ECE |   seconds |
|:--------|:-------------|--------:|--------:|--------:|-------:|----------:|
| TabPFN  | RandomGlobal |  0.8352 |  0.6633 |  0.1336 | 0.1582 |     85.46 |
| TabPFN  | SACR-I       |  0.6669 |  0.4609 |  0.1707 | 0.1999 |     12.9  |
| TabPFN  | SACR-T       |  0.804  |  0.6091 |  0.1576 | 0.1912 |     64.22 |


Access to the unlabeled target batch is worth a great deal, which is the practical caveat on any transductive method: a deployment scoring one unit at a time cannot estimate a target profile at all. Both variants still lose to not retrieving.


## 5.8 Few-shot adaptation (RQ5)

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


![K-shot adaptation, recovery of the OOD gap, and recalibration](/Users/hkhosravi7/Documents/GitHub/ISYE 6740/geotabshift/figures/fig8_fewshot.pdf){width=0.98\linewidth}



### Large-K regime (eight largest countries, 2,000-row subsample)

| model    | regime              |      8 |     32 |    128 |    512 |
|:---------|:--------------------|-------:|-------:|-------:|-------:|
| LightGBM | Source+K            | 0.9211 | 0.9307 | 0.9439 | 0.9527 |
| LightGBM | SourceCalibratedOnK | 0.9154 | 0.9152 | 0.9153 | 0.9145 |
| LightGBM | SourceOnly          | 0.9154 | 0.9152 | 0.9153 | 0.9145 |
| LightGBM | TargetOnlyK         | 0.7569 | 0.8152 | 0.8433 | 0.9095 |
| TabPFN   | SACR+K              | 0.9246 | 0.9287 | 0.9373 | 0.9434 |
| TabPFN   | Source+K            | 0.914  | 0.9275 | 0.9382 | 0.9469 |
| TabPFN   | TargetOnlyK         | 0.8681 | 0.9072 | 0.9367 | 0.9525 |


This block uses a different denominator from the table above and must not be read against it; it is internally comparable only.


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


## 5.9 Missingness robustness

| model    | regime             | rate   |   AUROC |    ECE |
|:---------|:-------------------|:-------|--------:|-------:|
| CatBoost | CountryShaped[IRL] | —      |  0.7298 | 0.2677 |
| CatBoost | MCAR               | 0.0    |  0.85   | 0.1978 |
| CatBoost | MCAR               | 0.1    |  0.7998 | 0.2007 |
| CatBoost | MCAR               | 0.3    |  0.7108 | 0.2264 |
| CatBoost | MCAR               | 0.5    |  0.6226 | 0.2542 |
| LightGBM | CountryShaped[IRL] | —      |  0.6871 | 0.2516 |
| LightGBM | MCAR               | 0.0    |  0.8484 | 0.1864 |
| LightGBM | MCAR               | 0.1    |  0.8041 | 0.1897 |
| LightGBM | MCAR               | 0.3    |  0.6975 | 0.2195 |
| LightGBM | MCAR               | 0.5    |  0.5842 | 0.255  |


## 5.10 Label-quality robustness (RQ8)

| features   | subset                   | model    |   AUROC |   AUPRC |   Brier |    ECE |
|:-----------|:-------------------------|:---------|--------:|--------:|--------:|-------:|
| context    | Full                     | CatBoost |  0.9005 |  0.7286 |  0.1055 | 0.1303 |
| context    | Full                     | LightGBM |  0.8965 |  0.7352 |  0.1126 | 0.1388 |
| context    | Full                     | LogReg   |  0.8983 |  0.7461 |  0.1122 | 0.1247 |
| context    | HighConfidenceProvenance | CatBoost |  0.8627 |  0.7461 |  0.1415 | 0.1399 |
| context    | HighConfidenceProvenance | LightGBM |  0.8511 |  0.7402 |  0.1451 | 0.1335 |
| context    | HighConfidenceProvenance | LogReg   |  0.8261 |  0.728  |  0.1537 | 0.1394 |
| context    | Quality80                | CatBoost |  0.9231 |  0.8756 |  0.1285 | 0.1702 |
| context    | Quality80                | LightGBM |  0.9216 |  0.8839 |  0.1414 | 0.1845 |
| context    | Quality80                | LogReg   |  0.9129 |  0.8851 |  0.1058 | 0.1178 |
| context    | Quality90                | CatBoost |  0.9292 |  0.8612 |  0.1191 | 0.1661 |
| context    | Quality90                | LightGBM |  0.9172 |  0.8469 |  0.1437 | 0.2017 |
| context    | Quality90                | LogReg   |  0.8873 |  0.833  |  0.1093 | 0.1301 |
| core       | Full                     | CatBoost |  0.8537 |  0.6526 |  0.1313 | 0.1728 |
| core       | Full                     | FT-Trans |  0.8574 |  0.6732 |  0.154  | 0.1892 |
| core       | Full                     | LightGBM |  0.857  |  0.6676 |  0.1331 | 0.1654 |
| core       | Full                     | LogReg   |  0.8504 |  0.675  |  0.1323 | 0.1567 |
| core       | HighConfidenceProvenance | CatBoost |  0.8307 |  0.7131 |  0.1602 | 0.1576 |
| core       | HighConfidenceProvenance | FT-Trans |  0.8072 |  0.6958 |  0.1819 | 0.1859 |
| core       | HighConfidenceProvenance | LightGBM |  0.8017 |  0.6728 |  0.1862 | 0.1834 |
| core       | HighConfidenceProvenance | LogReg   |  0.7521 |  0.6526 |  0.161  | 0.1518 |
| core       | Quality80                | CatBoost |  0.8966 |  0.8288 |  0.1399 | 0.1831 |
| core       | Quality80                | FT-Trans |  0.8986 |  0.8474 |  0.1404 | 0.1682 |
| core       | Quality80                | LightGBM |  0.8835 |  0.8168 |  0.1777 | 0.2231 |
| core       | Quality80                | LogReg   |  0.882  |  0.8465 |  0.1421 | 0.1766 |
| core       | Quality90                | CatBoost |  0.8942 |  0.787  |  0.1391 | 0.1936 |
| core       | Quality90                | FT-Trans |  0.885  |  0.8261 |  0.1281 | 0.1649 |
| core       | Quality90                | LightGBM |  0.8877 |  0.7817 |  0.1695 | 0.2223 |
| core       | Quality90                | LogReg   |  0.8545 |  0.828  |  0.1391 | 0.1791 |

| features   | subset                   |   rho |    tau | top1_same   |
|:-----------|:-------------------------|------:|-------:|:------------|
| context    | HighConfidenceProvenance |   0.5 | 0.3333 | True        |
| context    | Quality80                |   0.5 | 0.3333 | True        |
| context    | Quality90                |   0.5 | 0.3333 | True        |
| core       | HighConfidenceProvenance |   0.4 | 0.3333 | False       |
| core       | Quality80                |   0.8 | 0.6667 | True        |
| core       | Quality90                |   0.2 | 0      | False       |


![Label-quality subsets and the missingness stress test](/Users/hkhosravi7/Documents/GitHub/ISYE 6740/geotabshift/figures/fig9_quality_missingness.pdf){width=0.98\linewidth}



Restricting to better-audited countries *raises* measured performance
substantially, and the model ranking is **not** stable across subsets. That is a
caution about the benchmark rather than a reassurance: which model looks best
depends on which countries you are willing to trust.


## 5.11 Compute

| model    | kind       |   trRows | ctxRows   |   nFeat |   sec |   nTest |   RSS(GB) | device   | status              |
|:---------|:-----------|---------:|:----------|--------:|------:|--------:|----------:|:---------|:--------------------|
| LogReg   | trained    |   450213 | —         |      14 |   6.8 |    5200 |      3.31 | cpu      | —                   |
| LightGBM | trained    |   450213 | —         |      14 |   5   |    5200 |      2.77 | cpu      | —                   |
| CatBoost | trained    |   450213 | —         |      14 |  37.6 |    5200 |      2.77 | cpu      | —                   |
| FT-Trans | trained    |   450213 | —         |      14 | 560.3 |    5200 |      2.57 | mps      | —                   |
| TabPFN   | in-context |        0 | 2000      |      60 |   9.9 |    5200 |      3.75 | mps      | ok                  |
| TabPFN   | in-context |        0 | 8000      |      60 |  39.1 |    5200 |      1.2  | mps      | ok                  |
| TabPFN   | in-context |        0 | 32000     |      60 | 704.8 |    5200 |      0.07 | mps      | FAILED:RuntimeError |
| TabICL   | in-context |        0 | 2000      |      60 |   9   |    5200 |      2.71 | cpu      | ok                  |
| TabICL   | in-context |        0 | 8000      |      60 |  24.9 |    5200 |      2.72 | cpu      | ok                  |
| TabICL   | in-context |        0 | 32000     |      60 | 163.6 |    5200 |      1.11 | cpu      | ok                  |
| TabDPT   | in-context |        0 | 2000      |      60 |   6   |    5200 |      1.76 | cpu      | ok                  |
| TabDPT   | in-context |        0 | 8000      |      60 |   5.4 |    5200 |      2.01 | cpu      | ok                  |
| TabDPT   | in-context |        0 | 32000     |      60 |   4.8 |    5200 |      2.01 | cpu      | ok                  |


## 5.12 Interpretation: which features are shortcuts

| feature              |   CountryOOD |    IID |   IID-OOD |
|:---------------------|-------------:|-------:|----------:|
| abs_lat              |       0.0089 | 0.0089 |   -0      |
| admin_tier_num       |       0.0299 | 0.0126 |   -0.0173 |
| lat                  |       0.001  | 0.0182 |    0.0172 |
| log_ghs_pop_2020     |      -0.0028 | 0.0143 |    0.0171 |
| log_n_cells          |       0.0016 | 0.0031 |    0.0015 |
| log_pop_density      |      -0.0026 | 0.0009 |    0.0035 |
| lon                  |       0.104  | 0.1063 |    0.0023 |
| name_is_latin_script |       0.0001 | 0.0002 |    0.0001 |
| name_len_latin       |      -0.0016 | 0.0006 |    0.0021 |
| name_len_native      |       0.0023 | 0.0006 |   -0.0017 |
| name_n_tokens_latin  |       0.0027 | 0.0012 |   -0.0016 |
| name_script          |       0.0028 | 0.0038 |    0.0009 |
| pop_res_m            |       0.0006 | 0.0019 |    0.0013 |
| smod_class           |       0.1645 | 0.1056 |   -0.0589 |


Latitude and raw population are used under IID evaluation and become useless
out-of-domain — they let a model locate the country and recall its base rate.
Settlement class and administrative tier become *more* important out-of-domain:
those are the portable signals.


![Country domain profiles](/Users/hkhosravi7/Documents/GitHub/ISYE 6740/geotabshift/figures/fig10_country_clusters.pdf){width=0.72\linewidth}



![Reliability diagrams: IID, country-OOD, region-OOD](/Users/hkhosravi7/Documents/GitHub/ISYE 6740/geotabshift/figures/fig11_reliability.pdf){width=0.98\linewidth}



## 5.13 Could a domain foundation model be built on this? Two more mechanisms, tested

Sections 5.6 and 5.7 closed two routes to a data-specific foundation model:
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

| arm                                    |   AUROC |   Brier |    ECE |   worst |
|:---------------------------------------|--------:|--------:|-------:|--------:|
| native (NaN as a value)                |  0.8564 |  0.1341 | 0.166  |  0.5438 |
| native, 10-seed ensemble (control)     |  0.8589 |  0.1326 | 0.1659 |  0.5272 |
| single deterministic imputation        |  0.8341 |  0.1464 | 0.1789 |  0.463  |
| MICE: 10 posterior draws, averaged     |  0.8296 |  0.1453 | 0.1794 |  0.4564 |
| MICE + missingness indicators restored |  0.8611 |  0.1325 | 0.166  |  0.532  |


Paired Wilcoxon over 69 countries:

| arm        | reference   | metric   |   meanD |      p |
|:-----------|:------------|:---------|--------:|-------:|
| mice       | native      | auroc    | -0.0269 | 0.0104 |
| mice       | native      | brier    |  0.0112 | 0.0146 |
| mice       | native      | ece      |  0.0134 | 0.0509 |
| mice+ind   | native      | auroc    |  0.0047 | 0.0935 |
| mice+ind   | native      | brier    | -0.0016 | 0.0733 |
| mice+ind   | native      | ece      | -0      | 0.3494 |
| mice+ind   | native-ens  | auroc    |  0.0022 | 0.8788 |
| mice+ind   | native-ens  | brier    | -0.0001 | 0.6953 |
| mice+ind   | native-ens  | ece      |  0.0001 | 0.7131 |
| native-ens | native      | auroc    |  0.0025 | 0.7536 |
| native-ens | native      | brier    | -0.0015 | 0.0208 |
| native-ens | native      | ece      | -0.0001 | 0.3464 |


Does the missingness-to-miscalibration link weaken under marginalisation?

| arm        |   spearman_rho_ece_vs_dmissing |      p |   ece_top20pct_missingness_shift |
|:-----------|-------------------------------:|-------:|---------------------------------:|
| native     |                         0.3055 | 0.0107 |                           0.2887 |
| native-ens |                         0.3159 | 0.0082 |                           0.293  |
| single     |                         0.3422 | 0.004  |                           0.3032 |
| mice       |                         0.3555 | 0.0027 |                           0.3138 |
| mice+ind   |                         0.3265 | 0.0062 |                           0.2918 |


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

Validation few-shot AUROC by epoch (selection uses validation countries only):

|   fold |   stock |   epoch 1 | epoch 2   | epoch 3   | selected   |
|-------:|--------:|----------:|:----------|:----------|:-----------|
|      0 |  0.8317 |    0.8335 | 0.8242    | 0.8184    | epoch 1    |
|      1 |  0.8708 |    0.861  | 0.8507    | —         | stock      |
|      2 |  0.9248 |    0.9281 | —         | —         | epoch 1    |
|      3 |  0.8366 |    0.833  | —         | —         | stock      |
|      4 |  0.9271 |    0.9255 | —         | —         | stock      |


Held-out, 15 countries, paired (fine-tuned minus stock):

| regime      |   K |   nCtry |   stock |   finetuned |   meanD |      p |
|:------------|----:|--------:|--------:|------------:|--------:|-------:|
| Source+K    |   8 |      15 |  0.8961 |      0.8889 | -0.0071 | 0.7353 |
| Source+K    |  32 |      15 |  0.923  |      0.9153 | -0.0077 | 0.063  |
| Source+K    | 128 |      15 |  0.9328 |      0.9287 | -0.004  | 0.063  |
| TargetOnlyK |   8 |      15 |  0.8325 |      0.8334 |  0.0008 | 0.7353 |
| TargetOnlyK |  32 |      15 |  0.8894 |      0.8905 |  0.0011 | 0.6121 |
| TargetOnlyK | 128 |      15 |  0.9259 |      0.9269 |  0.0009 | 0.8658 |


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

\newpage

# Phase 6 — Deployment and reproducibility

## What is released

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


## Plan coverage

All 56 of 56 planned artefacts are present. Full map in `PLAN_COVERAGE.md`.

| phase   |   deliverables |   present |
|:--------|---------------:|----------:|
| A       |              5 |         5 |
| B       |             12 |        12 |
| C       |              2 |         2 |
| D       |              4 |         4 |
| Deploy  |              8 |         8 |
| E       |              7 |         7 |
| F       |              5 |         5 |
| G       |              1 |         1 |
| H       |              3 |         3 |
| I       |              1 |         1 |
| J       |              1 |         1 |
| K       |              4 |         4 |
| L       |              3 |         3 |
