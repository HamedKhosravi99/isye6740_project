# Table 2. U-Net Spatial Ablation Across Forecast Horizons

Validation results. Lower county-macro RMSE is better.

| Horizon | U-Net 3×3 RMSE | U-Net 1×1 RMSE | Difference (3×3 − 1×1) | 95% CI |
|---|---:|---:|---:|---|
| H1 | 0.301393 | 0.312141 | -0.010748 | [-0.013113, -0.005814] |
| H3 | 0.813780 | 0.838273 | -0.024493 | [-0.043420, -0.005382] |
| H6 | 1.426741 | 1.451795 | -0.025054 | [-0.073212, 0.014654] |
| H12 | 2.536668 | 2.612179 | -0.075512 | [-0.145462, -0.009656] |
| H24 | 4.280179 | 4.275426 | +0.004753 | [-0.095868, 0.113702] |

**Finding:** Only H1 remained statistically significant after Holm correction across five horizons.

**Related figure:** `figures/fig4_unet_grouped_rmse.pdf`

**Source:** `evaluation/unet_k3_vs_k1_all_horizons_val.csv`
