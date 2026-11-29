# Table 9. Worst-County Performance at H6

Validation results using the project's shared scorer. Lower RMSE is better.

| Model | Macro RMSE (mm) | Worst County | Worst-County RMSE (mm) | Prediction Files |
|---|---:|---|---:|---:|
| ConvLSTM 3x3 | 1.3878 | Charlton | 2.2086 | 3 |
| ConvLSTM 1x1 | 1.3825 | Effingham | 2.1567 | 3 |
| U-Net 3x3 | 1.4267 | Dade | 2.2393 | 3 |
| U-Net 1x1 | 1.4518 | Effingham | 2.1839 | 3 |
| LSTM | 1.3728 | Effingham | 2.1592 | 3 |
| TCN | 1.4042 | Effingham | 2.1759 | 3 |
| Bayesian County IND | 1.8990 | Charlton | 2.7396 | 1 |
| Bayesian County BYM | 1.8999 | Charlton | 2.7422 | 1 |
| Bayesian Region IND | 1.9022 | Charlton | 2.7329 | 1 |
| Bayesian Region BYM | 1.9018 | Charlton | 2.7353 | 1 |

**Notes:**

- All models are evaluated on the H6 validation split.
- Worst county is identified separately for each model.
- Neural models use three seeds where available; Bayesian models use a single SVI fit.
- Worst-county RMSE is descriptive and is not a paired statistical comparison.
- This table does not include the separate 2022 spatial hold-out experiment.
