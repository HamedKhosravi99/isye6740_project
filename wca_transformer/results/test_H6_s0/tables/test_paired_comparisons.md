# Paired Block-Bootstrap Comparison on 2022 test_common Split

**Protocol:** Shared paired weekly block-bootstrap (`src.score.compare`, B=1000 resamples).

**P-values:** Two-sided from normal approximation with bootstrap standard error; Holm step-down adjustment computed across the 4 headline metrics (RMSE, AUROC, AUPRC, Brier).


| Comparison Pair | Metric | Diff (A − B) [95% CI] | SE | Nominal p | Holm-adjusted p | Favors | Significant (Holm $\alpha=0.05$)? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **WCA vs Own-History Control** | `rmse` | -0.1061 [-0.1645, -0.0511] | 0.0293 | 0.0003 | 0.0009 | Model A (First) | **Yes** |
| **WCA vs Own-History Control** | `auroc` | +0.0088 [+0.0049, +0.0125] | 0.0020 | 0.0000 | 0.0000 | Model A (First) | **Yes** |
| **WCA vs Own-History Control** | `auprc` | +0.0296 [+0.0120, +0.0443] | 0.0083 | 0.0003 | 0.0009 | Model A (First) | **Yes** |
| **WCA vs Own-History Control** | `brier` | -0.0033 [-0.0063, -0.0003] | 0.0015 | 0.0285 | 0.0285 | Model A (First) | **Yes** |
| **WCA vs Ordinary Spatial Attention** | `rmse` | +0.0109 [-0.0225, +0.0383] | 0.0158 | 0.4909 | 0.9248 | Model B (Second) | **No** |
| **WCA vs Ordinary Spatial Attention** | `auroc` | -0.0013 [-0.0041, +0.0013] | 0.0014 | 0.3268 | 0.9248 | Model B (Second) | **No** |
| **WCA vs Ordinary Spatial Attention** | `auprc` | -0.0054 [-0.0163, +0.0047] | 0.0053 | 0.3083 | 0.9248 | Model B (Second) | **No** |
| **WCA vs Ordinary Spatial Attention** | `brier` | +0.0016 [+0.0001, +0.0033] | 0.0008 | 0.0571 | 0.2285 | Model B (Second) | **No** |
| **Ordinary Spatial Attention vs Own-History Control** | `rmse` | -0.1170 [-0.1642, -0.0667] | 0.0253 | 0.0000 | 0.0000 | Model A (First) | **Yes** |
| **Ordinary Spatial Attention vs Own-History Control** | `auroc` | +0.0102 [+0.0057, +0.0146] | 0.0022 | 0.0000 | 0.0000 | Model A (First) | **Yes** |
| **Ordinary Spatial Attention vs Own-History Control** | `auprc` | +0.0350 [+0.0176, +0.0503] | 0.0085 | 0.0000 | 0.0001 | Model A (First) | **Yes** |
| **Ordinary Spatial Attention vs Own-History Control** | `brier` | -0.0049 [-0.0077, -0.0023] | 0.0014 | 0.0003 | 0.0003 | Model A (First) | **Yes** |
| **WCA vs Climatology Baseline** | `rmse` | -0.7227 [-0.8975, -0.5705] | 0.0824 | 0.0000 | 0.0000 | Model A (First) | **Yes** |
| **WCA vs Climatology Baseline** | `auroc` | +0.3420 [+0.2907, +0.3979] | 0.0273 | 0.0000 | 0.0000 | Model A (First) | **Yes** |
| **WCA vs Climatology Baseline** | `auprc` | +0.5041 [+0.4289, +0.5749] | 0.0382 | 0.0000 | 0.0000 | Model A (First) | **Yes** |
| **WCA vs Climatology Baseline** | `brier` | -0.0528 [-0.0625, -0.0434] | 0.0049 | 0.0000 | 0.0000 | Model A (First) | **Yes** |
| **WCA vs Persistence Baseline** | `rmse` | -0.9871 [-1.1701, -0.8030] | 0.0929 | 0.0000 | 0.0000 | Model A (First) | **Yes** |
| **WCA vs Persistence Baseline** | `auroc` | +0.2520 [+0.2389, +0.2687] | 0.0076 | 0.0000 | 0.0000 | Model A (First) | **Yes** |
| **WCA vs Persistence Baseline** | `auprc` | +0.4484 [+0.4237, +0.4767] | 0.0137 | 0.0000 | 0.0000 | Model A (First) | **Yes** |
| **WCA vs Persistence Baseline** | `brier` | -0.0818 [-0.0981, -0.0661] | 0.0082 | 0.0000 | 0.0000 | Model A (First) | **Yes** |
