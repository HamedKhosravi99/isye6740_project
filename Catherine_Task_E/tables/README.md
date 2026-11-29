# Results Tables

## Overview

This directory contains 11 Markdown tables documenting Person E's model architectures, evaluation results, computational requirements, and final findings.

## Table Index

| Table | File | Description |
|---|---|---|
| 1 | table1_model_scope.md | Model scope and experimental setup |
| 2 | table2_unet_ablation.md | U-Net spatial ablation |
| 3 | table3_spatial_holdout.md | Geographic hold-out evaluation |
| 4 | table4_bayesian_hierarchy.md | Bayesian hierarchy comparison |
| 5 | table5_convlstm_ablation.md | ConvLSTM spatial ablation |
| 6 | table6_lstm_tcn.md | Temporal baseline comparison |
| 7 | table7_convlstm_vs_lstm.md | Spatial versus temporal model comparison |
| 8 | table8_compute_cost.md | Parameters, hardware, and training time |
| 9 | table9_worst_county_H6_val.md | Worst-county validation performance |
| 10 | table10_h6_test_common_full.md | Final six-model 2022 Test Common results |
| 11 | table11_h6_test_paired.md | Final paired comparisons and Holm correction |

## Final H6 Test Common Results

| Model | RMSE (mm) |
|---|---:|
| LSTM | 1.7712 |
| ConvLSTM 3x3 | 1.7950 |
| ConvLSTM 1x1 | 1.7987 |
| U-Net 3x3 | 1.8314 |
| TCN | 1.8644 |
| U-Net 1x1 | 1.9205 |

The U-Net 3x3 versus 1x1 comparison was statistically significant after Holm correction (adjusted p = 0.001472).

The ConvLSTM 3x3 versus 1x1 comparison was not statistically significant (adjusted p = 0.7185).

## Evaluation Splits

- Validation: used for model development, horizon comparisons, and Bayesian evaluation.
- Spatial hold-out: tests geographic generalization to unseen counties.
- 2022 test_common: final out-of-time evaluation after model selection.

These evaluation protocols should be reported separately.

## Recommended Files

For the main final report, prioritize:

- table10_h6_test_common_full.md
- table11_h6_test_paired.md
- table3_spatial_holdout.md
- table8_compute_cost.md

The previous four-model version of Table 10 is superseded by table10_h6_test_common_full.md.

## Related Materials

- ../figures/: report figures
- ../evaluation/: numerical summaries
- ../person_e_final_report_section.md: Person E final report draft
