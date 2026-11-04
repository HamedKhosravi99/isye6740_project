# Six-hour validation screening

2026-11-04; seed 0; 347,256 validation rows across 159 counties; Tesla T4.
Shared scorer with 13 weekly blocks and 1,000 bootstrap replicates.

| Variant | RMSE mm | AUROC | AUPRC | Brier |
|---|---:|---:|---:|---:|
| Own | 1.4144 | 0.9339 | 0.6788 | 0.0685 |
| Spatial | 1.3723 | 0.9412 | 0.7168 | 0.0634 |
| Isotropic | 1.3801 | 0.9372 | 0.7006 | 0.0659 |
| Upwind | 1.3833 | 0.9369 | 0.7027 | 0.0663 |
| WCA | 1.3568 | 0.9448 | 0.7265 | 0.0621 |

WCA is the candidate for final experiments: 4.1% lower RMSE than own history.
These are one-seed checkpoint-selected validation results, not final test results
or a significance claim. Paired differences have not been recomputed.

Included: original settings, hardware, epoch logs, completion markers and scorer
reports. val-scores.json contains a JSON string of formatted scorer output.
Predictions and checkpoints remain in the user's Drive; no artifact links or
checkpoint files are published here. Prediction upload through Git LFS is pending.
Next: own/WCA additional seeds, horizons, spatial folds, frozen test evaluation.
