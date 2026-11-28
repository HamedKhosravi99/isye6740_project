# Catherine Wang

## 1. ERA5 Weather Data Collection and Preprocessing

- Collected and preprocessed hourly ERA5 weather data for all 159 counties in Georgia, covering January 2020 through December 2022.
- Conducted exploratory data analysis and data quality checks to examine precipitation distributions, temporal variability, and county-level weather characteristics.

**Related notebooks:**
- `01_ERA5_Data_Collection.ipynb`
- `02_ERA5_Data_EDA.ipynb`

## 2. Spatial ConvLSTM Implementation and Evaluation

- Implemented ConvLSTM models in PyTorch to forecast accumulated precipitation at the county level using 72 hours of historical ERA5 weather variables.
- Compared two architectures:
  - **Spatial ConvLSTM (3×3):** Uses convolutional recurrent layers to capture spatial interactions among neighboring grid cells.
  - **Pointwise ConvLSTM (1×1):** Restricts convolution to individual grid cells, serving as a no-spatial-mixing control.
- Trained and evaluated both architectures across five forecast horizons (1, 3, 6, 12, and 24 hours), using three random seeds and a consistent experimental protocol.
- Conducted training on NVIDIA GPUs, including V100 and RTX A4000 hardware.

## 3. U-Net and Temporal Baselines

- Implemented and evaluated additional architectures for county-level precipitation prediction:
  - **U-Net (3×3):** A multiscale convolutional model for learning spatial precipitation patterns.
  - **Pointwise U-Net (1×1):** A no-spatial-mixing control without spatial pooling or interpolation.
  - **LSTM:** A shared temporal model that processes each county's own historical weather sequence.
  - **Temporal Convolutional Network (TCN):** A non-spatial temporal forecasting baseline.
- Evaluated the models across five forecast horizons using three random seeds.
- Compared the U-Net 3×3 and 1×1 versions using paired weekly-block bootstrap tests. Only the one-hour RMSE improvement remained statistically significant after Holm correction across the five horizons.

## 4. Hierarchical Bayesian Spatial Modeling

- Developed a two-stage hierarchical Bayesian hurdle framework for six-hour precipitation forecasting using NumPyro.
- Modeled precipitation using two components:
  - **Rainfall occurrence:** Bayesian logistic regression for the probability of positive precipitation.
  - **Positive rainfall amount:** Bayesian Gamma regression for precipitation intensity conditional on rainfall occurring.
- Incorporated county-level random effects into both components.
- Evaluated independent Gaussian and BYM-inspired spatial priors to investigate whether structured spatial dependence improves predictive performance.
- Extended the framework with region-level random intercepts based on Georgia's nine NOAA climate divisions, producing a region-to-county hierarchical structure.
- Compared four specifications:
  - County-level independent effects.
  - County-level BYM-inspired spatial effects.
  - NOAA region effects with independent county effects.
  - NOAA region effects with BYM-inspired county effects.
- Used stochastic variational inference, posterior predictive sampling, and paired bootstrap comparisons.

The results showed no meaningful improvement in precipitation-amount RMSE from adding static county-level spatial effects or NOAA region hierarchy. However, including region-level effects reduced the validation Brier score for precipitation occurrence, suggesting a potential benefit for probabilistic occurrence forecasting rather than point rainfall prediction.

## 5. Spatial Hold-Out and Zero-Shot Generalization

- Conducted a five-fold spatial hold-out experiment to evaluate whether spatial models generalize to counties whose precipitation target labels were excluded from training.
- Excluded held-out counties and their spatial buffer counties from the supervised training loss.
- Used validation observations from training counties only for model selection.
- Allowed meteorological input features from all counties while withholding held-out target labels.
- Evaluated the final models on the shared 2022 `test_common` origins using held-out counties only.

For six-hour accumulated precipitation, the spatial ConvLSTM (3×3) achieved a county-macro RMSE of **1.8167 mm**, compared with **1.8078 mm** for the pointwise ConvLSTM (1×1). The paired difference was **0.0089 mm** (95% bootstrap CI: −0.0286 to 0.0399; p = 0.611). This experiment found no statistically reliable evidence that spatial convolution improved zero-shot generalization to held-out counties at the six-hour horizon.

## 6. Model Evaluation and Reproducibility

- Used the project's shared evaluation framework to ensure consistent prediction formats and comparisons across model families, including:
  - County-macro RMSE comparisons across forecast horizons.
  - Three-seed neural network experiments.
  - Spatial versus non-spatial architecture ablations.
  - Paired weekly-block bootstrap confidence intervals.
  - Multiple-comparison adjustments for selected hypothesis tests.
  - Bayesian posterior predictive evaluation.
  - Five-fold spatial generalization testing.
- Organized model implementations, training and evaluation scripts, prediction files, and experiment summaries under `Catherine_Task_E/`.

**Catherine Wang**