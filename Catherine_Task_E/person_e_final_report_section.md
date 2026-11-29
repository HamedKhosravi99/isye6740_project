# Grid-Based, Temporal, and Bayesian Models (Person E)

## Methods

We investigated whether local spatial information improves short-term precipitation forecasting across Georgia's 159 counties. The prediction target was accumulated precipitation at horizons of 1, 3, 6, 12, and 24 hours, with the six-hour horizon designated as the primary comparison.

The experiments used the project's shared ERA5 data loader, 72-hour input histories, and standardized evaluation protocol. Training data came from 2020–2021, validation was conducted on designated 2021 blocks, and the final out-of-time evaluation used the shared 2022 `test_common` origins. Model selection was based on validation rather than final test performance.

### Grid-Based Neural Networks

We implemented ConvLSTM and U-Net models over the project's 18 × 19 spatial grid. To assess the contribution of spatial information within each architecture, we compared 3 × 3 convolutional kernels with pointwise 1 × 1 kernels.

The 3 × 3 variants can incorporate neighboring grid-cell information, whereas the 1 × 1 variants do not use spatial receptive fields in their convolutional layers. This comparison therefore provides an architecture-specific spatial ablation, although the models are not matched in parameter count.

### Temporal Baselines

We trained per-county LSTM and temporal convolutional network (TCN) baselines using each county's own input history. These models provide a temporal-only reference against which the grid-based architectures can be evaluated.

The headline neural experiments used 20 epochs and three random seeds (42, 123, and 456).

### Hierarchical Bayesian Models

We also fitted Bayesian hurdle models for precipitation occurrence and positive precipitation amount. The model variants compared independent county effects with BYM-inspired spatial effects and evaluated the addition of regional hierarchical structure based on Georgia's NOAA climate divisions.

These models provide a statistical alternative to the neural architectures and allow the role of spatial and regional structure to be examined through a different modeling approach.

### Evaluation

The primary metric was county-macro root mean squared error (RMSE): prediction errors were summarized within counties and then aggregated across counties. We also examined worst-county performance and model bias.

Uncertainty in model comparisons was assessed using the project's paired weekly-block bootstrap, with a Holm adjustment applied to the four specified H6 test comparisons. Three neural-network seeds were combined for the final evaluation.

Occurrence metrics such as AUROC, AUPRC, and Brier score were available only where the prediction files contained the corresponding probability forecasts; they were not imputed for amount-only neural models.

## Results

### Validation Across Forecast Horizons

Both ConvLSTM and U-Net were evaluated with 3 × 3 and 1 × 1 kernels at the 1-, 3-, 6-, 12-, and 24-hour horizons. The validation results indicated that spatial convolution did not provide a uniform improvement across architectures or lead times.

For ConvLSTM, the spatial configuration showed benefits at some horizons but not at the primary six-hour horizon. U-Net also exhibited horizon-dependent improvements rather than a consistent spatial advantage.

These findings motivated a separate final evaluation at the primary six-hour horizon.

### Final 2022 Six-Hour Evaluation

The final six-hour evaluation covered the same 1,456 shared 2022 forecast origins and 159 counties for each neural configuration. Three fixed seeds were evaluated per model.

| Model | County-macro RMSE (mm) | 95% bootstrap CI |
|---|---:|---|
| LSTM | 1.7712 | [1.5116, 2.0032] |
| ConvLSTM 3 × 3 | 1.7950 | [1.5331, 2.0232] |
| ConvLSTM 1 × 1 | 1.7987 | [1.5397, 2.0256] |
| U-Net 3 × 3 | 1.8314 | [1.5647, 2.0664] |
| TCN | 1.8644 | [1.5710, 2.1323] |
| U-Net 1 × 1 | 1.9205 | [1.6379, 2.1753] |

The temporal LSTM achieved the lowest numerical RMSE. ConvLSTM with 3 × 3 kernels and its 1 × 1 control performed similarly, while the spatial U-Net outperformed its pointwise counterpart.

The paired weekly-block bootstrap comparisons yielded:

| Comparison (A − B) | RMSE difference (mm) | 95% CI | Holm-adjusted p |
|---|---:|---|---:|
| ConvLSTM 3 × 3 − ConvLSTM 1 × 1 | −0.0037 | [−0.0243, 0.0161] | 0.7185 |
| U-Net 3 × 3 − U-Net 1 × 1 | −0.0891 | [−0.1412, −0.0439] | 0.001472 |
| LSTM − TCN | −0.0932 | [−0.2093, −0.0086] | 0.1980 |
| ConvLSTM 3 × 3 − LSTM | +0.0238 | [−0.0007, 0.0482] | 0.1980 |

Only the U-Net spatial-versus-pointwise comparison remained statistically significant after Holm correction across these four contrasts. Thus, the out-of-time results support an architecture-dependent benefit of spatial convolution rather than a universal advantage.

### Worst-County Performance

Worst-county RMSE varied across architectures. The final test evaluation identified Rabun as the worst county for the temporal LSTM, while White was the worst county for both ConvLSTM variants and both U-Net variants. These county-level diagnostics show that average statewide performance does not fully describe geographic variation in forecasting error.

### Spatial Hold-Out Evaluation

To test generalization to counties whose target labels were excluded from training, we evaluated ConvLSTM using the project's five geographic folds with a 50 km buffer.

At the six-hour horizon, spatial ConvLSTM achieved an RMSE of 1.8167 mm, compared with 1.8078 mm for its pointwise control. The paired difference was +0.0089 mm, with a 95% CI of [−0.0286, 0.0399] and p = 0.611.

These results provide no evidence that spatial convolution improves zero-shot geographic generalization under the evaluated protocol. This spatial hold-out evaluation is distinct from the ordinary 2022 out-of-time test.

### Bayesian Hierarchical Results

At the six-hour validation horizon, the four Bayesian specifications achieved similar precipitation RMSE:

| Bayesian specification | Validation RMSE (mm) |
|---|---:|
| County independent effects | 1.8990 |
| County BYM-inspired spatial effects | 1.8999 |
| Region hierarchical independent effects | 1.9022 |
| Region hierarchical BYM-inspired effects | 1.9018 |

The additional spatial and regional structure did not materially improve precipitation amount RMSE. Although the regional models showed somewhat lower occurrence Brier scores, these results should not be interpreted as a robust overall advantage without a corresponding corrected statistical analysis.

## Compute and Reproducibility

The neural models were trained with three fixed seeds and a 20-epoch budget. ConvLSTM used 8,701 trainable parameters for the 3 × 3 variant and 1,021 for the 1 × 1 control. U-Net used 200,785 and 22,609 trainable parameters, respectively.

During a documented independent H6 ConvLSTM rerun on an NVIDIA RTX A4000 GPU, the mean wall-clock training durations were 185.86 seconds for the 3 × 3 model and 173.84 seconds for the 1 × 1 model, each averaged over three seeds. These are measurements from the rerun, not recovered timestamps from the original experiments. Training durations for the other architectures were not consistently recorded.

All reported neural test metrics were computed from the shared 2022 `test_common` prediction files, using the project's common scorer.

## Discussion and Limitations

Our findings suggest that the usefulness of local spatial context depends on the forecasting architecture. U-Net benefited significantly from 3 × 3 spatial convolution at the six-hour horizon, while ConvLSTM did not show a detectable advantage over its pointwise control. The competitive performance of the temporal LSTM indicates that a county's own meteorological history contains substantial forecasting information.

Several limitations should qualify these conclusions. First, the spatial and pointwise convolutional variants differ substantially in trainable parameter count, so the observed U-Net improvement cannot be attributed exclusively to spatial access rather than model capacity. Second, the data resolution of 0.25 degrees may limit the representation of localized precipitation processes. Third, ERA5 is a reanalysis product: retrospective data assimilation and the relationship between ERA5 meteorological fields and modeled precipitation may produce optimistic performance estimates compared with real-time operational forecasts. Consequently, these results establish predictive associations under the specified data and evaluation protocol, not causal effects.

Finally, a failure to reject the null hypothesis for ConvLSTM does not establish that spatial information has no value. It indicates that this experiment did not detect a reliable improvement at the six-hour horizon.

## Suggested Report Figures and Tables

Primary results: Table 10 (final H6 test metrics) and Table 11 (paired comparisons).

Supporting results: ConvLSTM and U-Net horizon ablations, the five-fold spatial hold-out comparison, Bayesian hierarchy diagnostics, worst-county performance, and compute-budget information.


## Computational Cost and Reproducibility

Independent H6 timing reruns were conducted to document the
computational requirements of the neural and hierarchical Bayesian
forecasting models. All neural configurations used 20 training epochs
with three fixed random seeds (42, 123, and 456) on an NVIDIA RTX
A4000 GPU. Mean wall-clock training times were 185.86 +/- 0.95 s for
spatial ConvLSTM (3x3), 173.84 +/- 1.01 s for pointwise ConvLSTM
(1x1), 40.02 +/- 2.56 s for spatial U-Net (3x3), 36.00 +/- 1.33 s
for pointwise U-Net (1x1), 46.23 +/- 1.21 s for LSTM, and
146.74 +/- 1.44 s for TCN. Reported uncertainties are sample standard
deviations across three seeds.

The hierarchical Bayesian hurdle models were timed on CPU using
500 stochastic variational inference steps per occurrence and
positive-amount component. The County IND and County BYM
configurations required 70.37 s and 94.37 s, respectively, measured
as the sum of per-variant Wet and Gamma processing times. The
corresponding Region IND and Region BYM configurations required
119.78 s and 165.24 s, measured as the sum of their complete
component command durations. The Bayesian timings are single-run
measurements, and the County and Region timings differ in scope,
so they should not be interpreted as a strictly controlled
performance comparison.

All timing measurements were made in independent H6 reruns, and
previously selected model checkpoints were preserved. These timings
are distinct from the full training budgets spanning five forecast
horizons. Model parameter counts, training budgets, hardware,
individual timing measurements, and reproducibility limitations
are summarized in Table 8.
