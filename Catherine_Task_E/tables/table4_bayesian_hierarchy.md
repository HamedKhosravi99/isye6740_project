# Table 4. Hierarchical Bayesian Model Comparison

Six-hour precipitation forecasting on the validation split.

| Model | County-Macro RMSE (mm) | Occurrence Brier Score |
|---|---:|---:|
| County IND | 1.898998 | 0.087010 |
| County BYM | 1.899886 | 0.086995 |
| Region + County IND | 1.902222 | 0.085545 |
| Region + County BYM | 1.901828 | 0.085528 |

## Paired RMSE Comparisons

| Comparison | RMSE Difference | 95% CI | Holm-adjusted p |
|---|---:|---|---:|
| Region IND − County IND | +0.003224 | [-0.000349, 0.008031] | 0.485547 |
| Region BYM − County BYM | +0.001941 | [-0.001650, 0.006835] | 0.786863 |
| Region BYM − Region IND | -0.000394 | [-0.001573, 0.000398] | 0.786863 |

**Finding:** Regional hierarchy did not significantly improve precipitation RMSE, but the region-augmented models achieved lower validation occurrence Brier scores.

**Limitations:** The Bayesian hurdle components were fitted separately with stochastic variational inference. The spatial prior is BYM-inspired rather than an exact BYM2 implementation.

**Related figure:** `figures/fig7_bayesian_four_metrics.pdf`

**Source:** `evaluation/bayes_region_h6_final_comparisons.csv`
