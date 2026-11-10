# Held-out six-hour transformer results, seed 0

Corrected CPU follow-up imported 2026-11-10. These results supersede the exploratory validation-only follow-up, not the original validation records.

| Model | RMSE mm | AUROC | AUPRC | Brier |
|---|---:|---:|---:|---:|
| Spatial | 1.6629 | 0.9428 | 0.7450 | 0.0611 |
| WCA | 1.6738 | 0.9415 | 0.7396 | 0.0627 |
| Own history | 1.7799 | 0.9326 | 0.7100 | 0.0660 |
| Train-only climatology | 2.3965 | 0.5994 | 0.2355 | 0.1155 |
| Persistence | 2.6609 | 0.6895 | 0.2913 | 0.1445 |

Shared 2022 test_common: 1,456 origins, 159 counties, 231,504 rows. Saved shared-scorer comparisons support spatial exchange versus own history; no incremental wind-conditioning benefit is demonstrated. WCA-minus-spatial RMSE is +0.0109 mm, 95% CI [-0.0225,+0.0383]. One seed only; uncertainty does not include retraining variability.

## Contents

- experiment_summary.md: reviewed interpretation.
- source/gemini_experiment_summary.md: original handoff wording, retained for provenance; use the reviewed summary for conclusions.
- tables/: original structured scores, paired contrasts, county results and source/checkpoint provenance.
- figures/: original PNG and vector PDF results figures.
- scripts/generate_corrected_followup.py: supplied scoring/plotting pipeline; its VM paths require adaptation. It consumes precomputed predictions and does not execute inference or generate baselines.
- prediction_manifest.json: required Parquet filenames, sizes, checksums and destination paths.

Holm adjustment is within each pair across four headline metrics. Separate percentile intervals and normal-approximation p-values can disagree near a threshold; report the method rather than changing it after seeing outcomes. County win counts are descriptive, not independent binomial trials.

## Remaining prediction transfer

Prediction binaries remain in Drive and are not included in this commit. GitHub connector uploads do not implement Git LFS and local Git authentication was unavailable. From the authenticated VM, pull this branch, then use `python -m wca_transformer.import_predictions --source /path/to/followup_cpu_corrected/predictions`. The helper checks hashes and canonical split truth before copying into results/preds. Then commit exactly those manifest-listed files and push via normal Git with Git LFS installed. Never commit bare pointers without uploading their LFS objects.

Independent import checks reproduced the three transformer headline point metrics and county wins, and verified row alignment, occurrence labels (>1 mm), finite values and probability bounds. No training, test tuning, or checkpoint changes were performed here. The raw-data and baseline runs and bootstrap were not independently rerun. The handoff lacks measured inference runtime and a complete executable inference history; preserve/add these if available. Existing manuscript PDFs describe validation-only findings and need revision before presenting these test results.
