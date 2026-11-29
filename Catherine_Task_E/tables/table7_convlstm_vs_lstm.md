# Table 7. Spatial ConvLSTM vs Temporal LSTM

Three-seed validation comparison. Lower county-macro RMSE is better.

| Horizon | ConvLSTM 3x3 RMSE | LSTM RMSE | Difference (A − B) | 95% CI | p-value |
|---|---:|---:|---:|---|---:|
| H1 | 0.2863 | 0.3011 | -0.0148 | [-0.0202, -0.0080] | 1.534e-05 |
| H3 | 0.7830 | 0.7946 | -0.0116 | [-0.0257, 0.0018] | 0.07114 |
| H6 | 1.3878 | 1.3728 | +0.0150 | [-0.0112, 0.0571] | 0.3923 |
| H12 | 2.4067 | 2.4118 | -0.0050 | [-0.0626, 0.0545] | 0.8725 |
| H24 | 3.9954 | 4.0338 | -0.0384 | [-0.0712, 0.0064] | 0.05417 |

**Note:** The displayed p-values are unadjusted. Interpret multiple horizon comparisons with appropriate multiplicity correction.

**Related figure:** `../figures/fig11_convlstm_vs_lstm_all_horizons.pdf`

**Source:** `../evaluation/convlstm_temporal_all_horizons_bar_summary.csv`
