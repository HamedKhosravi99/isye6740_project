# Table 8. Model Compute and Reproducibility

| Model | Trainable parameters (logged) | Training budget | Hardware (logged) | Training time |
|---|---:|---|---|---|
| ConvLSTM 3x3 | 8,701 | 20 epochs × 3 seeds × 5 horizons | NVIDIA RTX A4000 | 185.86 ± 0.95 s |
| ConvLSTM 1x1 | 1,021 | 20 epochs × 3 seeds × 5 horizons | NVIDIA RTX A4000 | 173.84 ± 1.01 s |
| U-Net 3x3 | 200,785 | 20 epochs × 3 seeds × 5 horizons | NVIDIA RTX A4000 | Not recorded |
| U-Net 1x1 | 22,609 | 20 epochs × 3 seeds × 5 horizons | NVIDIA RTX A4000 | Not recorded |
| LSTM | 19,009 | 20 epochs × 3 seeds × 5 horizons | GPU model not recorded | Not recorded |
| TCN | 124,161 | 20 epochs × 3 seeds × 5 horizons | GPU model not recorded | Not recorded |
| Bayesian county IND/BYM | Not directly comparable | 500 SVI steps per component | CPU | Not recorded |
| Bayesian region IND/BYM | Not directly comparable | 500 SVI steps per component | CPU | Not recorded |

**Spatial hold-out:** ConvLSTM 3x3 and 1x1, 5 geographic folds, seed 42, up to 20 epochs per fold, NVIDIA RTX A4000.

**Notes:**

- Neural network parameter counts are extracted from training logs.
- Hardware is reported only when supported by logs or the documented execution setup.
- The Bayesian hurdle models were fitted separately for occurrence and positive rainfall amount.
- Bayesian latent dimensions are not directly comparable to neural network trainable parameter counts.
- No reliable elapsed training times were found in the initial log audit.
- Epoch counts describe the maximum training budget, not necessarily the best checkpoint epoch.

**Architecture capacity note:** ConvLSTM 3x3 has 8,701 trainable parameters versus 1,021 for ConvLSTM 1x1 (8.52x). U-Net 3x3 has 200,785 versus 22,609 for U-Net 1x1 (8.88x). These spatial ablations are not parameter-matched. ConvLSTM checkpoints also contain a non-trainable grid_index buffer with 318 elements; this buffer is excluded from parameter counts.


**Training-time measurement:** ConvLSTM wall-clock times were measured during an independent H6 rerun using 20 epochs and seeds 42, 123, and 456. Values are mean ± sample SD. Other models' historical training times were not recorded. These timings are not directly comparable with models trained under different workloads or environments.
