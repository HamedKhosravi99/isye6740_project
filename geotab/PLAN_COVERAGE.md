# Plan coverage

56/56 artefacts present.

| phase   | plan_step   | deliverable                                         | artefact                                         | present   |    bytes |
|:--------|:------------|:----------------------------------------------------|:-------------------------------------------------|:----------|---------:|
| A       | 1           | Freeze dataset version                              | metadata/dataset_version.json                    | True      |      754 |
| A       | 2           | Download parquet, codebook, caveats, quality matrix | data/raw/local_web_census_merged.parquet         | True      | 65482837 |
| A       | 3           | Inspect schema                                      | metadata/schema_audit.csv                        | True      |     5831 |
| A       | 4           | Verify duplicates (relation_primary filter)         | metadata/dataset_version.json                    | True      |      754 |
| A       | 5-6         | Website provenance understood; target defined       | metadata/feature_roles.csv                       | True      |    35001 |
| B       | 7           | Build feature_roles.csv                             | metadata/feature_roles.csv                       | True      |    35001 |
| B       | 8           | Remove semantic / post-outcome leakage              | metadata/leakage_report.csv                      | True      |    45830 |
| B       | 9           | Feature-target correlations                         | metadata/leakage_report.csv                      | True      |    45830 |
| B       | 10          | Categorical association (Cramer's V)                | metadata/leakage_report.csv                      | True      |    45830 |
| B       | 11          | Mutual information                                  | metadata/leakage_report.csv                      | True      |    45830 |
| B       | 12          | Single-feature predictive screening                 | metadata/single_feature_screen.csv               | True      |    17094 |
| B       | 13          | Missingness-only predictive screening               | metadata/missingness_report.csv                  | True      |    16293 |
| B       | 14-16       | Flag, review and remove confirmed leakage           | metadata/adjudication_diagnostics.csv            | True      |     7005 |
| B       | 17          | Feature-feature redundancy                          | metadata/feature_redundancy.csv                  | True      |      558 |
| B       | 18-19       | Freeze X_core and X_context                         | configs/features.json                            | True      |     1825 |
| B       | 3.12        | Leaky vs leakage-safe sanity experiment             | results/leakage_sanity.csv                       | True      |      849 |
| B       | 3.12+       | Decomposition of the leakage-safe IID score         | results/core_iid_decomposition.csv               | True      |      726 |
| C       | 20-22       | Quick screen of 10 conventional classifiers         | results/baseline_screen.csv                      | True      |     1603 |
| C       | 23          | Retain LogReg + LightGBM + CatBoost                 | results/baseline_screen.csv                      | True      |     1603 |
| D       | 24          | Leakage-safe IID baselines                          | results/iid_ood_all.csv                          | True      |    16575 |
| D       | 25          | Country-held-out folds                              | metadata/country_folds.csv                       | True      |    14375 |
| D       | 26-28       | Country-OOD baselines and degradation               | results/ood_drop.csv                             | True      |      767 |
| D       | 5.x         | Region-held-out split                               | results/region_ood.csv                           | True      |     6107 |
| E       | 29          | FT-Transformer                                      | results/iid_ood_ft.csv                           | True      |     2290 |
| E       | 30          | TabPFN                                              | results/tfm_budget_tabpfn.csv                    | True      |     1102 |
| E       | 31          | TabICL                                              | results/tfm_budget_tabicl.csv                    | True      |     1099 |
| E       | 32          | TabDPT (retrieval foundation model)                 | results/tfm_retrieval_tabdpt.csv                 | True      |    87223 |
| E       | 33          | Equal context budgets                               | results/tfm_budget_tabicl.csv                    | True      |     1099 |
| E       | 34          | Best-feasible / compute track                       | results/compute_efficiency.csv                   | True      |      798 |
| E       | 4.25        | Matched-row classical baselines                     | results/matched_eval.csv                         | True      |     3970 |
| F       | 35          | Country domain profiles                             | results/country_distance_combined.csv            | True      |   668107 |
| F       | 36          | Feature-distribution distance                       | results/country_distance_numeric_wasserstein.csv | True      |   643361 |
| F       | 37          | Missingness distance                                | results/country_distance_missingness_l1.csv      | True      |   644283 |
| F       | 38          | Shift severity vs degradation                       | results/shift_severity_regression.csv            | True      |     2345 |
| F       | 39-40       | Country clustering / low-coverage domains           | results/country_clusters.csv                     | True      |     9934 |
| G       | 41-47       | K-shot adaptation and Recovery(K)                   | results/fewshot.csv                              | True      |   260521 |
| H       | 48-53       | Retrieval baselines                                 | results/tfm_retrieval_tabpfn.csv                 | True      |   297698 |
| H       | 54-55       | SACR-I and SACR-T                                   | results/sacr_variants.csv                        | True      |     3548 |
| H       | 56          | SACR ablations                                      | results/tfm_retrieval_tabpfn.csv                 | True      |   297698 |
| I       | 57-60       | Natural / MCAR / country-shaped missingness         | results/missingness.csv                          | True      |     6499 |
| J       | 61-65       | Label-quality subsets and ranking stability         | results/quality_ranking_stability.csv            | True      |      412 |
| K       | 66-68       | Brier, ECE, reliability diagrams                    | figures/fig11_reliability.png                    | True      |   277660 |
| K       | 69          | Country bootstrap                                   | results/bootstrap_macro_auroc.csv                | True      |     1294 |
| K       | 70-71       | Paired tests with Holm correction                   | results/paired_tests.csv                         | True      |     3260 |
| K       | 72          | Worst-domain analysis                               | results/TABLE_main.csv                           | True      |      867 |
| L       | 73          | Feature importance                                  | results/feature_importance_iid_vs_ood.csv        | True      |     6838 |
| L       | 74          | Shortcut analysis (IID vs OOD importance)           | results/shortcut_analysis.csv                    | True      |     1127 |
| L       | 75-77       | Error analysis on hardest / shifted countries       | results/error_analysis_countries.csv             | True      |    26655 |
| Deploy  | 6.1         | Repository structure                                | README.md                                        | True      |     7013 |
| Deploy  | 6.2         | Reproducibility package                             | requirements.txt                                 | True      |     1519 |
| Deploy  | 8           | Manuscript draft                                    | paper/geotabshift_draft.md                       | True      |    66099 |
| Deploy  | report      | Results report                                      | RESULTS_REPORT.md                                | True      |    37865 |
| Deploy  | 0           | Consolidated CRISP-DM report                        | paper/GeoTabShift_CRISPDM_Report.pdf             | True      |   424062 |
| Deploy  | 8           | Manuscript, typeset                                 | paper/geotabshift_draft.pdf                      | True      |   108152 |
| Deploy  | report      | Results report, typeset                             | paper/RESULTS_REPORT.pdf                         | True      |    59983 |
| Deploy  | 4           | Leakage certificate, typeset                        | paper/LEAKAGE_AUDIT.pdf                          | True      |    57232 |