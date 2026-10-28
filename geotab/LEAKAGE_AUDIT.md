# Leakage audit certificate

**Verdict: the final feature sets contain no variable that requires a website to
exist, and no residual missingness channel.**

## The four checks

| Check | What it tests | Where |
|---|---|---|
| A - provenance | Could this value exist before the census observed a website? | `metadata/feature_roles.csv` |
| B/C - association | Correlation, Cramer's V, mutual information with the target | `metadata/leakage_report.csv` |
| D - single-feature power | Cross-validated AUROC/AUPRC of each column alone | `metadata/single_feature_screen.csv` |
| E - missingness-only power | AUROC of the missingness indicator alone, globally and within (country, tier) | `metadata/missingness_report.csv` |

Check E is the one a purely semantic audit misses. Every site-level panel in this
deposit is populated only for the units that carry a URL, so its *missingness
indicator* is a near-perfect target proxy even when the values are masked. Those
columns are removed, not imputed.

## Outcome

| Role | Columns |
|---|---|
| LEAKAGE_DROP | 88 |
| USE_CORE | 28 |
| USE_CONTEXT | 10 |
| IDENTIFIER_DROP | 9 |
| QUALITY_ONLY | 5 |
| REDUNDANT_DROP | 3 |
| FILTER | 2 |
| TARGET | 2 |
| DOMAIN | 1 |

- **X_core**: 14 features, all produced by instruments that never see a website
  (OpenStreetMap geometry and name tags, the JRC population and settlement rasters).
- **X_context**: 10 additional features that are pre-outcome but describe the
  *reach of the instrument* (knowledge-base coverage) or the *domain* rather than
  the unit. Held out of X_core deliberately and reported as an ablation.

## Three adjudication rules for the borderline survivors

- **Rule V** - near-zero information: fewer than two observed values, or observed on
  under 0.5% of rows.
- **Rule S** - domain proxy: constant within country in >= 90% of countries, which
  would smuggle the held-out country back in as a predictor. Demoted to X_context.
- **Rule R** - residual missingness leakage: the missingness indicator still separates
  the classes *inside* a (country, tier) cell at AUROC >= 0.60.

Rule R is what separates the two population columns:

| Column | missingness AUROC (global) | missingness AUROC (within stratum) | Decision |
|---|---|---|---|
| `ghs_pop_2020` (JRC raster) | 0.786 | **0.4999** | keep in X_core - a coverage artefact of the raster layer, constant within a (country, tier) cell |
| `population` (Wikidata/OSM) | 0.820 | **0.626** | demote to X_context - the same knowledge-base coverage that drives URL discovery |

## Empirical evidence that the control worked

| Model | IID test AUROC |
|---|---|
| All columns except the literal target | **1.0000** |
| X_core (leakage-controlled) | 0.9853 |
| X_core with randomised missingness blind | 0.9837 |

- The naive model is **perfect**, which is the cautionary result: without the audit
  this benchmark is meaningless.
- Destroying the missingness channel entirely (drawing every NA from the observed
  training marginal rather than merely imputing it) changes X_core by
  **0.0016 AUROC**. There is no missingness back-door left.

## Why X_core still scores 0.9853 IID, and why that is not leakage

A single (country x administrative tier) target-rate lookup, fitted on the training
split alone, reaches **0.9686**. The target is close to a property of the stratum:
the census found websites overwhelmingly for governing-tier units in
well-instrumented countries. An IID row split lets any flexible model memorise that
stratum, which is precisely why the country-held-out split is the informative one -
macro-country AUROC falls to about 0.85 there, and worst-country AUROC below chance.

## The closest call

`smod_class` (JRC settlement class) is the tightest survivor of Rule R, at a
within-stratum missingness AUROC of **0.592** against a threshold of 0.60. Its
blanks follow the availability of the settlement raster at the unit's
representative point, which is a property of the geometry rather than of the
website search. Two facts make keeping it defensible: the randomised-blind
experiment above removes the entire missingness channel at a cost of
0.0016 AUROC, and `results/core_iid_decomposition.csv` reports an
`X_core_no_geo` variant for readers who want the sensitivity. Nothing in the
paper's conclusions turns on this feature.

## Per-feature certificate

### Provenance: what instrument produced each feature

| feature               | set       | instrument                                                       | needsSite   | verdict          |
|:----------------------|:----------|:-----------------------------------------------------------------|:------------|:-----------------|
| abs_lat               | X_core    | derived from OpenStreetMap latitude                              | False       | KEEP (X_core)    |
| admin_tier_num        | X_core    | OpenStreetMap admin_level tag                                    | False       | KEEP (X_core)    |
| country_n_units_log   | X_context | count of units in the country (unlabeled)                        | False       | KEEP (X_context) |
| has_geonames_id       | X_context | presence of a GeoNames feature id                                | False       | KEEP (X_context) |
| has_national_code     | X_context | presence of a national administrative code                       | False       | KEEP (X_context) |
| has_population        | X_context | presence of the Wikidata/OSM population tag                      | False       | KEEP (X_context) |
| has_wikidata_qid      | X_context | presence of a Wikidata item for the unit                         | False       | KEEP (X_context) |
| language              | X_context | dominant official language of the country                        | False       | KEEP (X_context) |
| lat                   | X_core    | OpenStreetMap boundary geometry / label point                    | False       | KEEP (X_core)    |
| log_ghs_pop_2020      | X_core    | JRC GHS-POP R2023A zonal sum over the unit polygon               | False       | KEEP (X_core)    |
| log_n_cells           | X_core    | JRC GHS-POP contributing grid-cell count                         | False       | KEEP (X_core)    |
| log_pop_density       | X_core    | derived from GHS-POP sum and cell count                          | False       | KEEP (X_core)    |
| log_population        | X_context | Wikidata / national API / OSM population tag                     | False       | KEEP (X_context) |
| lon                   | X_core    | OpenStreetMap boundary geometry / label point                    | False       | KEEP (X_core)    |
| name_is_latin_script  | X_core    | Unicode script of the native name                                | False       | KEEP (X_core)    |
| name_len_latin        | X_core    | OpenStreetMap Latinised name tag                                 | False       | KEEP (X_core)    |
| name_len_native       | X_core    | OpenStreetMap native name tag                                    | False       | KEEP (X_core)    |
| name_n_tokens_latin   | X_core    | OpenStreetMap Latinised name tag                                 | False       | KEEP (X_core)    |
| name_script           | X_core    | Unicode script of the native name                                | False       | KEEP (X_core)    |
| national_code_scheme  | X_context | which national administrative scheme applies                     | False       | KEEP (X_context) |
| pop_res_m             | X_core    | JRC GHS-POP grid resolution used for the unit                    | False       | KEEP (X_core)    |
| smod_class            | X_core    | JRC GHS-SMOD settlement class at the unit's representative point | False       | KEEP (X_core)    |
| sovereignty_contested | X_context | curated contested-territory registry                             | False       | KEEP (X_context) |
| tier_share_in_country | X_context | share of the country's units at this tier (unlabeled)            | False       | KEEP (X_context) |

### Diagnostics

`miss%` overall missing rate; `SF-AUROC` single-feature cross-validated AUROC;
`missAUROC` AUROC of the missingness indicator alone, globally and then within a
(country, tier) cell; `AUROC(strat)` the feature's own within-stratum AUROC;
`%ctryConst` share of countries in which the feature takes a single value.

| feature               |   miss% |   SF-AUROC | missAUROC   | missAUROC(strat)   |   AUROC(strat) |   %ctryConst |
|:----------------------|--------:|-----------:|:------------|:-------------------|---------------:|-------------:|
| abs_lat               |  0.473  |     0.7598 | 0.5029      | 0.5011             |         0.5222 |       0.5405 |
| admin_tier_num        |  0      |     0.8011 | —           | —                  |         0.5    |       1.0811 |
| country_n_units_log   |  0      |     0.8633 | —           | —                  |         0.5    |     100      |
| has_geonames_id       |  0      |     0.8582 | —           | —                  |         0.6596 |       4.8649 |
| has_national_code     |  0      |     0.8535 | —           | —                  |         0.5681 |       3.7838 |
| has_population        |  0      |     0.8197 | —           | —                  |         0.6261 |       3.2432 |
| has_wikidata_qid      |  0      |     0.7634 | —           | —                  |         0.6468 |      17.8378 |
| language              |  0.0157 |     0.829  | 0.5         | 0.5                |         0.5    |     100      |
| lat                   |  0.473  |     0.7682 | 0.5029      | 0.5011             |         0.5003 |       0.5405 |
| log_ghs_pop_2020      | 54.5589 |     0.8348 | 0.7856      | 0.4999             |         0.7163 |       1.6216 |
| log_n_cells           | 54.5589 |     0.8388 | 0.7856      | 0.4999             |         0.5414 |       1.6216 |
| log_pop_density       | 55.1391 |     0.8164 | 0.7829      | 0.5016             |         0.6718 |       1.6216 |
| log_population        | 58.7603 |     0.87   | 0.8204      | 0.6261             |         0.7199 |       1.0811 |
| lon                   |  0.473  |     0.8094 | 0.5029      | 0.5011             |         0.4899 |       0.5405 |
| name_is_latin_script  |  0.1081 |     0.5699 | 0.5006      | 0.4998             |         0.499  |      54.5946 |
| name_len_latin        |  0.1006 |     0.5461 | 0.5006      | 0.4998             |         0.4572 |       0      |
| name_len_native       |  0.1061 |     0.5527 | 0.5006      | 0.4997             |         0.4468 |       0      |
| name_n_tokens_latin   |  0.1006 |     0.5427 | 0.5006      | 0.4998             |         0.4538 |       3.2432 |
| name_script           |  0.1081 |     0.5824 | 0.5006      | 0.4998             |         0.5018 |      52.973  |
| national_code_scheme  | 69.9494 |     0.8886 | 0.8433      | 0.5665             |         0.5415 |      45.4054 |
| pop_res_m             | 54.5589 |     0.7915 | 0.7856      | 0.4999             |         0.5    |       1.6216 |
| smod_class            | 66.5228 |     0.8728 | 0.8501      | 0.5917             |         0.5403 |       1.0811 |
| sovereignty_contested |  0      |     0.5055 | —           | —                  |         0.4999 |      94.0541 |
| tier_share_in_country |  0      |     0.9459 | —           | —                  |         0.5    |       1.0811 |
