# Table 5. ConvLSTM Spatial Ablation Across Horizons

Three-seed validation comparison. Lower county-macro RMSE is better.

| Horizon | ConvLSTM 3x3 RMSE | ConvLSTM 1x1 RMSE | Difference (A − B) | 95% CI | p-value |
|---|---:|---:|---:|---|---:|
| H1 | 0.2863 | 0.3053 | -0.0190 | [-0.0261, -0.0099] | 2.064e-05 |
| H3 | 0.7830 | 0.8046 | -0.0216 | [-0.0318, -0.0094] | 0.0007162 |
| H6 | 1.3878 | 1.3825 | +0.0053 | [-0.0233, 0.0485] | 0.8 |
| H12 | 2.4067 | 2.3845 | +0.0223 | [-0.0334, 0.0928] | 0.5453 |
| H24 | 3.9954 | 4.0878 | -0.0923 | [-0.1390, -0.0377] | 0.000968 |

**Note:** The displayed p-values are unadjusted. Interpret multiple horizon comparisons with appropriate multiplicity correction.

**Related figure:** `../figures/fig9_convlstm_k3_vs_k1_all_horizons.pdf`

**Source:** `../evaluation/convlstm_temporal_all_horizons_bar_summary.csv`
