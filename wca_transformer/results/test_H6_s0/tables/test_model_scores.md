# Model Scores on Shared 2022 test_common Split

**Split:** `test_common` (2022-01-01 to 2022-12-30) | **Rows:** 231,504 (1,456 origins × 159 Georgia counties) | **Horizon:** H=6 h

**Scorer:** `src.score.score` (Weekly block-bootstrap B=1000, 95% CIs)


| Model Architecture | County RMSE (mm) [95% CI] | RMSE ex Top 1% (mm) | MAE (mm) | Bias (mm) | AUROC | AUPRC | Brier Score [95% CI] | ECE | Worst County (RMSE) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **WCA (Wind-Conditioned)** | 1.6738 [1.4310, 1.8807] | 1.2217 | 0.5769 | -0.0604 | 0.9415 | 0.7396 | 0.0627 [0.0500, 0.0748] | 0.0148 | Dade (2.2208) |
| **Ordinary Spatial Attention** | 1.6629 [1.4317, 1.8654] | 1.1985 | 0.5783 | -0.0753 | 0.9428 | 0.7450 | 0.0611 [0.0485, 0.0733] | 0.0052 | White (2.2205) |
| **Own-History Control** | 1.7799 [1.5239, 2.0071] | 1.2964 | 0.6004 | -0.1197 | 0.9326 | 0.7100 | 0.0660 [0.0518, 0.0789] | 0.0165 | White (2.3878) |
| **Climatology Baseline (train-only)** | 2.3965 [2.0826, 2.6883] | 1.6880 | 1.2706 | +0.2254 | 0.5994 | 0.2355 | 0.1155 [0.0982, 0.1323] | 0.0423 | White (3.4330) |
| **Persistence Baseline (lag-6)** | 2.6609 [2.2707, 2.9865] | 2.2766 | 0.9100 | +0.0000 | 0.6895 | 0.2913 | 0.1445 [0.1165, 0.1730] | 0.1445 | White (3.6862) |
