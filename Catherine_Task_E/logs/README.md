# Experiment Logs

## Overview

This directory contains execution logs from Person E's model training, evaluation, and reproducibility experiments.

## Subdirectories

### spatial_holdout/

Logs from five-fold geographic ConvLSTM training and evaluation.

### timed_h6/

Logs and timing records from the independently rerun ConvLSTM H6 experiments.

### test_common/

Logs from the final 2022 Test Common inference and evaluation runs.

## Information Recorded

Depending on the experiment, logs may contain:

- Model configuration
- Forecast horizon
- Random seed
- Device information
- Training losses and validation metrics
- Best checkpoint epoch
- Prediction and scoring progress
- Runtime measurements for timed experiments

## Training Time

Earlier training runs did not consistently record elapsed training time.

The documented ConvLSTM H6 rerun measured wall-clock time explicitly. Its summary is available at:

../evaluation/convlstm_h6_training_times.csv

Inference time should not be interpreted as training time.

## Storage

Most raw logs are retained on the research server and do not need to be included in the GitHub repository.

Report-ready results are available in ../evaluation/ and ../tables/.
