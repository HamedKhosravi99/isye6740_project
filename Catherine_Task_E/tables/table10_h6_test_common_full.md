# Table 10. H6 Test Common Performance (2022)

Out-of-time evaluation using the shared 2022 test_common origins and county-macro aggregation. Three fixed seeds per model; lower RMSE is better.

| Model | RMSE (mm) | 95% CI | Worst County | Worst-County RMSE (mm) | Seeds |
|---|---:|---|---|---:|---:|
| LSTM | 1.7712 | [1.5116, 2.0032] | Rabun | 2.5139 | 3 |
| ConvLSTM 3x3 | 1.7950 | [1.5331, 2.0232] | White | 2.4716 | 3 |
| ConvLSTM 1x1 | 1.7987 | [1.5397, 2.0256] | White | 2.5216 | 3 |
| U-Net 3x3 | 1.8314 | [1.5647, 2.0664] | White | 2.6136 | 3 |
| TCN | 1.8644 | [1.5710, 2.1323] | White | 2.4895 | 3 |
| U-Net 1x1 | 1.9205 | [1.6379, 2.1753] | White | 2.7008 | 3 |

**Note:** All model checkpoints were fixed before this test evaluation. ConvLSTM H6 checkpoints were regenerated using the established training configuration. The separate spatial hold-out results are not pooled here.
