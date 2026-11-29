# Table 3. Zero-Shot Spatial Hold-Out: ConvLSTM

Six-hour precipitation forecasting on the shared 2022 test_common split.

| Model | County-Macro RMSE (mm) |
|---|---:|
| ConvLSTM 3×3 | 1.816665 |
| ConvLSTM 1×1 | 1.807796 |

| Statistical Comparison | Value |
|---|---|
| RMSE difference (3×3 − 1×1) | +0.008869 mm |
| 95% paired bootstrap CI | [-0.028573, 0.039920] |
| p-value | 0.6112 |
| Spatial folds | 5 |
| Random seed | 42 |
| Evaluation counties | 159 held-out counties across folds |

**Finding:** There was no statistically reliable improvement from spatial convolution for zero-shot held-out county forecasting at H6.

**Related figure:** `figures/fig2_spatial_holdout_h6.pdf`

**Source:** `evaluation/convlstm_spatialholdout_k3_vs_k1_H6_test_common.csv`
