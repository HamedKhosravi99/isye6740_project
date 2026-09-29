# Proposed Project: Small Transformers for Weather Forecasting

**Proposed by:** Valentine Vlasov  
**Course:** ISYE 6740 — Computational Data Analysis  
**Status:** Project proposal; results have not yet been obtained.

## Executive Summary

We propose to develop a compact transformer for multivariate temperature forecasting using the Jena Climate dataset. We will compare it with linear, tree-based, recurrent, and convolutional models, then investigate how patching, input history length, and additional weather variables affect forecasting accuracy and computational cost.

The primary task is to predict the next 24 hourly temperatures from the previous 72 hours of weather measurements. The dataset is straightforward to use, allowing the project to focus on machine learning architecture and controlled experiments. The goal is to determine when a small transformer provides enough improvement to justify its additional complexity. This is a supervised prediction project; causal inference is outside its scope.

## Dataset

- **Source:** [Jena Climate on Kaggle](https://www.kaggle.com/datasets/mnassrib/jena-climate).
- **Origin:** Weather station at the Max Planck Institute for Biogeochemistry in Jena, Germany.
- **Period:** Commonly used 2009–2016 extract.
- **Size:** Approximately 420,000 rows, with one timestamp and 14 numeric weather measurements. The exact count will be verified for the downloaded version.
- **Frequency:** One observation every 10 minutes; approximately 70,000 observations after conversion to hourly resolution.
- **Structure:** A multivariate time series from a single station, rather than independent observations from multiple locations.

| Columns | Description |
|---|---|
| `Date Time` | Observation timestamp |
| `T (degC)` | Air temperature; forecasting target |
| `Tpot (K)` | Potential temperature |
| `Tdew (degC)` | Dew point temperature |
| `p (mbar)` | Atmospheric pressure |
| `rh (%)` | Relative humidity |
| `VPmax (mbar)` | Saturation water-vapor pressure |
| `VPact (mbar)` | Actual water-vapor pressure |
| `VPdef (mbar)` | Water-vapor pressure deficit |
| `sh (g/kg)` | Specific humidity |
| `H2OC (mmol/mol)` | Water-vapor concentration |
| `rho (g/m**3)` | Air density |
| `wv (m/s)` | Wind speed |
| `max. wv (m/s)` | Maximum wind speed |
| `wd (deg)` | Wind direction |

Dataset documentation: [Max Planck weather-station variable definitions](https://www.bgc-jena.mpg.de/wetter/Weatherstation.pdf) and [TensorFlow's Jena forecasting tutorial](https://www.tensorflow.org/tutorials/structured_data/time_series).

## Prediction Task and Preprocessing

For each forecast origin, the model receives a historical window of weather measurements and predicts a vector of future temperatures:

$$
X_t \in \mathbb{R}^{L \times d}
\quad\longrightarrow\quad
\hat{y}_t = (\hat{T}_{t+1},\ldots,\hat{T}_{t+H}) \in \mathbb{R}^{H}.
$$

The primary configuration uses history length $L=72$ hours and forecast horizon $H=24$ hours. Here, $d$ is the number of features after preprocessing. All future temperatures are predicted simultaneously, without an autoregressive rollout.

Preprocessing will include:

1. Parse and sort timestamps; check duplicates, irregular intervals, and missing observations.
2. Treat invalid sentinel measurements, including wind values of `-9999`, as missing and use a documented, past-only handling rule.
3. Sample the last available ten-minute observation in each completed hour, preserving the instantaneous-temperature target.
4. Encode wind direction using sine/cosine components and add cyclic time-of-day and time-of-year features.
5. Standardize inputs and targets using training-set statistics only.
6. Create sliding input/target windows without allowing forecast targets to cross split boundaries.

Only weather measurements available at the forecast origin will be used. Future observed humidity, pressure, or wind will not enter the predictors.

## Proposed Transformer Architecture

The initial architecture is a small encoder-only transformer implemented in PyTorch.

| Component | Starting configuration |
|---|---|
| Input | Historical window with shape `batch × L × d` |
| Embedding | Linear projection from `d` features to 64 dimensions |
| Position information | Positional encoding |
| Encoder | 3 transformer layers with 4 attention heads |
| Feedforward block | Hidden dimension 128, nonlinear activation, residual connections, and layer normalization |
| Regularization | Dropout 0.1 and validation-based early stopping |
| Forecasting head | Flatten encoder outputs and apply a linear projection to `H` temperature predictions |
| Optimization | AdamW with validation-selected learning rate and weight decay |
| Loss | Mean squared error averaged over examples and forecast horizons |

$$
\mathcal{L}=\frac{1}{NH}\sum_{i=1}^{N}\sum_{h=1}^{H}
(T_{i,h}-\hat{T}_{i,h})^2.
$$

These are starting choices rather than fixed optimal hyperparameters. Parameter counts will be reported for every configuration.

### Patch-Based Variant

We will compare the standard transformer with a version that groups consecutive observations into tokens. With a six-hour patch, a 72-hour input becomes 12 tokens instead of 72. Each patch concatenates its hourly features and is projected to a 64-dimensional embedding before positional encoding and transformer processing.

This is inspired by PatchTST, but is a joint-variable patch encoder rather than a full reproduction of PatchTST's channel-independent architecture. We will report both encoder and total parameter counts: a shorter token sequence also changes the size of the flattened forecasting head. A matched-size pooled-head comparison can be added if necessary to distinguish tokenization effects from head-size effects.

## Comparison Models

| Model | Implementation | Purpose |
|---|---|---|
| Persistence | Repeat the latest observed temperature across the horizon | Minimum forecasting baseline |
| Daily seasonal persistence | Repeat the corresponding temperatures from the previous day | Test the value of daily periodicity |
| Ridge regression | Multi-output regression on flattened historical inputs | Strong regularized linear baseline |
| XGBoost | One regressor per forecast horizon, using the same flattened history | Nonlinear tree-based baseline |
| LSTM | Small recurrent encoder with a direct `H`-value output head | Compare attention with recurrent sequence modeling |
| 1D CNN | Temporal convolutions followed by a direct forecasting head | Compare attention with local temporal pattern learning |
| Standard transformer | One token per hourly observation | Reference attention architecture |
| Patched transformer | One token per consecutive block of hours | Main architectural comparison |

Learned models will receive equivalent historical information and use identical forecast origins. Neural baselines will use comparable tuning budgets and roughly comparable capacity where practical. We will report model size rather than assume parameter counts are identical. An established PatchTST implementation may be added as an extension, after the primary comparisons work.

## Experimental Design

### Primary Benchmark

- Use a chronological **70% training / 15% validation / 15% test** split.
- Train with a 72-hour history and predict the next 24 hourly temperatures.
- Select preprocessing and hyperparameters using training and validation data only.
- Compare all models on identical test forecast origins.
- Repeat neural training with at least three random seeds.

### Architectural and Input Ablations

| Experiment | Configurations | Question |
|---|---|---|
| History length | 24, 72, 168 hours | Does longer context help, and which models use it effectively? |
| Forecast horizon | 6, 24, 72 hours | Does the relative advantage change as forecasting becomes harder? |
| Patch size | 1, 3, 6, 12 hours | What is the accuracy–efficiency trade-off from patching? |
| Input variables | Temperature alone versus all available weather variables | Do additional measurements improve forecasts? |

We will vary one factor at a time around the primary configuration rather than run the full Cartesian product. Core models will receive selected context-length and horizon comparisons; detailed patch experiments will focus on the transformer variants.

### Metrics and Interpretation

- **MAE and RMSE in degrees Celsius**, calculated after inverse transformation.
- Error separately at each forecast horizon, rather than only one pooled score.
- Error by season to identify variation in forecasting difficulty.
- Training time, inference time, parameter count, and peak memory where measurable, on documented hardware.
- Mean and variation across random seeds.

Overlapping forecasting windows are dependent observations. If uncertainty intervals or significance tests are reported, we will use a temporal block-based procedure rather than treat every window as independent.

## Literature Review

### Time-Series Architecture and Baselines

**Zeng et al. (2023), _Are Transformers Effective for Time Series Forecasting?_ — AAAI.** This paper demonstrates that simple linear models can be competitive with transformer forecasting methods on the benchmarks studied. It motivates including a strong linear baseline and testing whether architectural complexity produces useful gains. Our ridge model is a linear baseline, not an exact reproduction of DLinear.

**Nie et al. (2023), _A Time Series Is Worth 64 Words: Long-Term Forecasting with Transformers_ — ICLR.** PatchTST groups consecutive observations into patches and uses channel-independent modeling. It directly motivates our patch-size and context-length experiments. Our simpler patch encoder adapts the idea while keeping the project manageable.

**Liu et al. (2024), _iTransformer: Inverted Transformers Are Effective for Time Series Forecasting_ — ICLR.** iTransformer represents variables as tokens rather than following conventional timestamp-based tokenization. It supports treating input representation as a substantive design choice. It is relevant related work; reproducing it is optional.

**_Timer-XL: Long-Context Transformers for Unified Time Series Forecasting_ (2025) — ICLR.** This work investigates long-context transformer forecasting across different time-series settings. It motivates evaluating whether extra history improves our compact model, without requiring foundation-model training or reproduction of its full architecture.

### Weather-Specific Research

**Ayodele et al. (2024), _Mixed-Input Residual Network for Air Temperature Forecasting by Low-Power Embedded Devices_ — FUOYE Journal of Engineering and Technology.** This study evaluates a compact architecture combining convolutional and bidirectional LSTM components on Jena and a second weather dataset. It directly supports the application choice and the emphasis on accuracy versus model compactness. It also motivates CNN and LSTM comparison models.

**_End-to-End Data-Driven Weather Prediction_ (2025) — Nature.** Aardvark Weather combines observation processing with a vision-transformer backbone to produce global and station forecasts. It provides recent context for learned weather forecasting. Its spatial data, inputs, and scale differ substantially from this project, so it will be discussed as background rather than used as a direct baseline.

Together, these studies motivate a focused question: **under a common single-station forecasting protocol, when do patching, longer history, and multivariate inputs improve a compact transformer's accuracy and efficiency?**

## Expected Contribution and Scope

The project will deliver an implemented transformer, a patched variant, reproducible baseline comparisons, and controlled ablations. A useful outcome can be either a transformer advantage or evidence that simpler models achieve similar accuracy at lower cost.

Conclusions will concern forecasting at this station and this dataset. We will not claim global weather forecasting performance or a new state-of-the-art architecture. Results from published papers will provide context rather than directly comparable scores unless their data preparation, split, horizon, and evaluation match ours. In particular, the prepared “Weather” benchmark in some forecasting papers is not necessarily the same Jena extract used here.

## References

1. [Jena Climate dataset — Kaggle](https://www.kaggle.com/datasets/mnassrib/jena-climate).
2. [Max Planck Institute — Weather-station variable documentation](https://www.bgc-jena.mpg.de/wetter/Weatherstation.pdf).
3. [TensorFlow — Time Series Forecasting with Jena Climate](https://www.tensorflow.org/tutorials/structured_data/time_series).
4. Zeng, A., Chen, M., Zhang, L., and Xu, Q. (2023). [Are Transformers Effective for Time Series Forecasting?](https://ojs.aaai.org/index.php/AAAI/article/view/26317). AAAI.
5. Nie, Y., Nguyen, N. H., Sinthong, P., and Kalagnanam, J. (2023). [A Time Series Is Worth 64 Words: Long-Term Forecasting with Transformers](https://arxiv.org/abs/2211.14730). ICLR.
6. Liu, Y., et al. (2024). [iTransformer: Inverted Transformers Are Effective for Time Series Forecasting](https://openreview.net/forum?id=JePfAI8fah). ICLR.
7. [Timer-XL: Long-Context Transformers for Unified Time Series Forecasting](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d09820e292f915d77fa717d228c425ee-Abstract-Conference.html). ICLR, 2025.
8. Ayodele, K. P., et al. (2024). [Mixed-Input Residual Network for Air Temperature Forecasting by Low-Power Embedded Devices](https://journal.engineering.fuoye.edu.ng/index.php/engineer/article/view/1103). FUOYE Journal of Engineering and Technology, 9(1), 7–16. DOI: [10.4314/fuoyejet.v9i1.2](https://doi.org/10.4314/fuoyejet.v9i1.2).
9. [End-to-End Data-Driven Weather Prediction](https://www.nature.com/articles/s41586-025-08897-0). Nature, 641, 1172–1179, 2025.
