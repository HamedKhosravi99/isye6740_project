# Table 6. Per-County Temporal LSTM vs TCN

Three-seed validation comparison. Lower county-macro RMSE is better.

| Horizon | LSTM RMSE | TCN RMSE | Difference (A − B) | 95% CI | p-value |
|---|---:|---:|---:|---|---:|
| H1 | 0.3011 | 0.3034 | -0.0023 | [-0.0057, 0.0003] | 0.131 |
| H3 | 0.7946 | 0.8006 | -0.0060 | [-0.0221, 0.0063] | 0.3971 |
| H6 | 1.3728 | 1.4042 | -0.0314 | [-0.0542, -0.0090] | 0.009686 |
| H12 | 2.4118 | 2.4679 | -0.0561 | [-0.1090, -0.0022] | 0.06801 |
| H24 | 4.0338 | 4.2494 | -0.2156 | [-0.4535, -0.0022] | 0.09223 |

**Note:** The displayed p-values are unadjusted. Interpret multiple horizon comparisons with appropriate multiplicity correction.

**Related figure:** `../figures/fig10_lstm_vs_tcn_all_horizons.pdf`

**Source:** `../evaluation/convlstm_temporal_all_horizons_bar_summary.csv`
