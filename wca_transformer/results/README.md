# Transformer experiment results

- [Held-out 2022 test results](test_H6_s0/README.md): corrected CPU follow-up, seed 0, six-hour horizon; primary result for the final write-up.
- [Original validation screening](validation_H6_s0/README.md): all five variants, seed 0, six-hour horizon; used for checkpoint/model selection, not independent final evidence.

Test result: ordinary spatial attention RMSE 1.6629 mm; WCA 1.6738 mm; own history 1.7799 mm. Spatial exchange improves on own history; no incremental WCA benefit is demonstrated. Refer to the per-result README for uncertainty, limitations, source provenance and verification status.

Prediction binaries require a separate Git LFS transfer. See test_H6_s0/prediction_manifest.json and python -m wca_transformer.import_predictions --help. The existing validation-only manuscript PDFs have not yet been revised to incorporate these test results.
