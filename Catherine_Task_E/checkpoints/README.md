# Model Checkpoints

## Overview

This directory stores trained model checkpoints for Person E's precipitation forecasting experiments across 159 Georgia counties.

## Models

- ConvLSTM with 3x3 and 1x1 convolution kernels
- U-Net with 3x3 and 1x1 convolution kernels
- Per-county LSTM
- Temporal Convolutional Network (TCN)

## Experimental Configuration

- Input: 72 hours of historical ERA5 weather variables
- Forecast horizons: 1, 3, 6, 12, and 24 hours
- Random seeds: 42, 123, and 456
- Training budget: 20 epochs
- Checkpoint selection: best validation performance

## Naming Convention

Examples:

- convlstm_k3_H6_seed42_e20_best.pt
- convlstm_k1_H6_seed42_e20_best.pt
- unet_k3_H6_seed42_e20_best.pt
- unet_k1_H6_seed42_e20_best.pt
- lstm_H6_seed42_e20_best.pt
- tcn_H6_seed42_e20_best.pt

The suffix e20 indicates the 20-epoch training configuration. The best checkpoint is selected using validation performance.

## Spatial Hold-Out

The spatial_holdout/ subdirectory contains ConvLSTM checkpoints from five geographic folds with a 50 km buffer.

These models were trained without supervised labels from held-out and buffer counties. They must not be confused with ordinary ConvLSTM checkpoints.

## Storage

Checkpoints are retained on the research server and are not necessarily tracked by Git because of their file sizes.

The training and evaluation scripts are located in the parent Catherine_Task_E directory.
