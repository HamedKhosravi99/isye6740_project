# Table 1. Person E — Model Families and Spatial Controls

| Priority | Model Family | Spatial Model / Core Implementation | Non-Spatial Control |
|---|---|---|---|
| Core | ConvLSTM | ConvLSTM on the 18×19 ERA5 grid using 3×3 convolution kernels | ConvLSTM with 1×1 kernels (no spatial mixing) |
| Core | U-Net | Spatial U-Net on the ERA5 grid with 3×3 convolution kernels | Pointwise U-Net with 1×1 kernels and no spatial pooling/interpolation |
| Core | LSTM / TCN per county | Temporal-only models using each county's historical weather sequence | Temporal-only by design |
| Core | Bayesian hierarchical spatial model | County effects nested within nine NOAA climate divisions, with optional BYM-inspired spatial random effects | Independent county effects without a spatial random effect |

## Research Questions

- Does spatial information improve county-level precipitation forecasting?
- Are improvements consistent across forecast horizons and architectures?
- Do spatial models generalize to geographically held-out counties?
- Does Bayesian spatial hierarchy improve rainfall amount or occurrence prediction?

## Experimental Design

- Study area: 159 counties in Georgia.
- Forecast horizons: 1, 3, 6, 12, and 24 hours for neural models.
- Neural experiments: 3 random seeds for the main validation comparisons.
- Bayesian experiments: 6-hour forecast horizon.
- Spatial generalization: 5-fold geographic hold-out with buffer counties.
- Evaluation: County-macro RMSE and additional shared scoring metrics.
