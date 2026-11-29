# Evaluation Results

## Overview

This directory contains numerical evaluation results and statistical comparisons for Person E's forecasting experiments.

## Main Analyses

### Spatial Ablations

- ConvLSTM 3x3 versus 1x1
- U-Net 3x3 versus 1x1
- Forecast horizons: 1, 3, 6, 12, and 24 hours
- Three random seeds per neural configuration

### Temporal Baselines

- LSTM versus TCN
- Spatial ConvLSTM versus temporal LSTM

### Hierarchical Bayesian Models

The Bayesian comparisons evaluate four specifications:

- County independent effects
- County BYM-inspired spatial effects
- NOAA region effects with independent county effects
- NOAA region effects with BYM-inspired county effects

### Spatial Hold-Out

The ConvLSTM experiment uses five geographic folds and evaluates held-out counties on 2022 test_common origins.

### Final 2022 Test Common

Six neural configurations were evaluated at the six-hour horizon using three random seeds:

- ConvLSTM 3x3 and 1x1
- U-Net 3x3 and 1x1
- LSTM and TCN

The report-ready results are in:

- ../tables/table10_h6_test_common_full.md
- ../tables/table11_h6_test_paired.md

## Statistical Methods

The project uses county-macro aggregation, paired weekly-block bootstrap confidence intervals, and Holm adjustments for selected comparisons.

The final H6 paired comparisons use 1,000 bootstrap resamples.

## Training Time

The file convlstm_h6_training_times.csv records actual wall-clock training durations from an independent H6 rerun.

- ConvLSTM 3x3: 185.86 +/- 0.95 seconds
- ConvLSTM 1x1: 173.84 +/- 1.01 seconds

These values are mean +/- sample standard deviation across three seeds.

## Related Directories

- ../figures/: visualizations
- ../tables/: formatted results
- ../../results/preds/: prediction files in the shared format
