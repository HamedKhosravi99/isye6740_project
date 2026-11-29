# Figures

## Overview

This directory contains 11 report-ready figures from Person E's experiments, generally available in both PNG and PDF formats.

## Figure Index

| Figure | Description |
|---|---|
| Figure 1 | U-Net spatial ablation across forecast horizons |
| Figure 2 | ConvLSTM spatial hold-out at H6 |
| Figure 3 | Bayesian hierarchical model comparison |
| Figure 4 | Grouped U-Net RMSE comparison |
| Figure 5 | U-Net spatial effect with confidence intervals |
| Figure 6 | Neural architecture comparison at H6 |
| Figure 7 | Bayesian comparison across four metrics |
| Figure 8 | Spatial hold-out bar charts |
| Figure 9 | ConvLSTM 3x3 versus 1x1 across five horizons |
| Figure 10 | LSTM versus TCN across five horizons |
| Figure 11 | ConvLSTM versus LSTM across five horizons |

## Generation Scripts

The main scripts are located in the parent directory:

- make_report_figures.py
- prepare_barchart_scores.py
- make_comparison_barcharts.py
- make_convlstm_temporal_figures.py

## Usage

PNG files are convenient for previews and presentations. PDF files are preferable when vector graphics are needed in the final report.

These figures primarily document validation and spatial hold-out analyses. The final six-model 2022 Test Common evaluation is documented separately in Tables 10 and 11.

## Interpretation

Spatial 3x3 and pointwise 1x1 configurations are not parameter-matched. Reported spatial gains may therefore partly reflect differences in model capacity.
