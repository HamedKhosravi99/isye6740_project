# Table 11. H6 Test Common Paired Comparisons

Paired weekly-block bootstrap, 1,000 resamples, three fixed seeds per model. Holm correction across the four specified RMSE comparisons.

| Comparison (A - B) | RMSE Difference (mm) | 95% CI | Raw p | Holm p | Significant |
|---|---:|---|---:|---:|---|
| ConvLSTM 3x3 - ConvLSTM 1x1 | -0.0037 | [-0.0243, 0.0161] | 0.7185 | 0.7185 | No |
| U-Net 3x3 - U-Net 1x1 | -0.0891 | [-0.1412, -0.0439] | 0.000368 | 0.001472 | Yes |
| LSTM - TCN | -0.0932 | [-0.2093, -0.0086] | 0.08614 | 0.198 | No |
| ConvLSTM 3x3 - LSTM | +0.0238 | [-0.0007, 0.0482] | 0.06599 | 0.198 | No |

**Note:** A negative RMSE difference favors model A. These comparisons use the same 2022 test_common origins and are separate from the spatial hold-out experiment.
