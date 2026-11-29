# Table 8. Model Compute and Reproducibility

| Model | Trainable parameters | Training budget | Hardware | H6 training time |
|---|---:|---|---|---:|
| ConvLSTM 3x3 | 8,701 | 20 epochs x 3 seeds x 5 horizons | NVIDIA RTX A4000 | 185.86 +/- 0.95 s |
| ConvLSTM 1x1 | 1,021 | 20 epochs x 3 seeds x 5 horizons | NVIDIA RTX A4000 | 173.84 +/- 1.01 s |
| U-Net 3x3 | 200,785 | 20 epochs x 3 seeds x 5 horizons | NVIDIA RTX A4000 | 40.02 +/- 2.56 s |
| U-Net 1x1 | 22,609 | 20 epochs x 3 seeds x 5 horizons | NVIDIA RTX A4000 | 36.00 +/- 1.33 s |
| LSTM | 19,009 | 20 epochs x 3 seeds x 5 horizons | NVIDIA RTX A4000 (timed rerun) | 46.23 +/- 1.21 s |
| TCN | 124,161 | 20 epochs x 3 seeds x 5 horizons | NVIDIA RTX A4000 (timed rerun) | 146.74 +/- 1.44 s |
| Bayesian County IND | Not directly comparable | 500 SVI steps per component | CPU | 70.37 s |
| Bayesian County BYM | Not directly comparable | 500 SVI steps per component | CPU | 94.37 s |
| Bayesian Region IND | Not directly comparable | 500 SVI steps per component | CPU | 119.78 s |
| Bayesian Region BYM | Not directly comparable | 500 SVI steps per component | CPU | 165.24 s |

**Spatial hold-out:** ConvLSTM 3x3 and 1x1, five geographic folds, seed 42, up to 20 epochs per fold, NVIDIA RTX A4000.

**Training-time measurement:**

- All reported times come from independent six-hour (H6) timing reruns, not from the original five-horizon training campaign.
- Neural-network times are mean +/- sample standard deviation across seeds 42, 123, and 456, using 20 epochs per run. They measure complete training-command wall-clock time.
- Bayesian models were timed once per configuration, with 500 SVI steps for each of the rainfall-occurrence (Wet) and positive-amount (Gamma) components. No standard deviation is reported.
- Bayesian County times are the sums of per-variant Wet and Gamma loop timings, including posterior sampling and validation diagnostics within each variant. Shared script initialization and data preparation are excluded.
- Bayesian Region times sum the complete Wet and Gamma command durations, including setup, training, and posterior processing.
- Because the County and Region Bayesian timing scopes differ, their wall-clock times are descriptive and are not strictly comparable.
- CPU timing runs used an AMD Ryzen 9 7950X server. Neural-network H6 timing runs used an NVIDIA RTX A4000.
- For LSTM and TCN, the GPU model is confirmed for the independent timing reruns; the original training hardware was not logged.

**Architecture capacity note:** ConvLSTM 3x3 has 8,701 trainable parameters versus 1,021 for ConvLSTM 1x1 (8.52x). U-Net 3x3 has 200,785 versus 22,609 for U-Net 1x1 (8.88x). These spatial ablations are not parameter-matched. ConvLSTM checkpoints also contain a non-trainable grid_index buffer with 318 elements, excluded from parameter counts.

**Reproducibility notes:**

- Neural-network parameter counts are extracted from training logs.
- Epoch counts describe the maximum training budget, not necessarily the best checkpoint epoch.
- Bayesian hurdle models were fitted separately for precipitation occurrence and positive rainfall amount.
- Bayesian latent dimensions are not directly comparable to neural-network trainable parameter counts.
- Original validation-selected checkpoints were preserved; independent timing reruns used separate checkpoint directories.
- Supporting timing CSVs are stored in `Catherine_Task_E/evaluation/`.
