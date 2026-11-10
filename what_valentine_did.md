# Valentine — Role C

- 2026-11-04: Prepared `wca_transformer/` with temporal/spatial transformer,
  own-history control, distance/fixed-wind/learned-WCA variants, resumable training,
  shared-scoring export, spatial-fold assembly, and Colab launcher saving to Drive.
  Preparation itself did not execute model training. Later imported five completed
  six-hour seed-0 validation runs and added baseline comparison/result packaging.
- 2026-11-10: Imported the corrected CPU follow-up from Drive into
  `wca_transformer/results/test_H6_s0/`: held-out test tables, paired comparisons,
  county-level results, PNG/PDF figures, original scoring script and provenance.
  Independently reproduced three transformer point metrics and row-alignment checks.
  Spatial attention test RMSE 1.6629 mm; WCA 1.6738; own-history 1.7799.
  Spatial exchange helps; incremental WCA benefit is not established.
  Reviewed summary corrects overstrong original interpretation; original is retained
  under source/. Single-seed limitation remains. No retraining or test tuning here.
  Prediction binaries remain in Drive pending normal Git LFS upload; checksums and
  validated import helper committed. Local Git authentication was unavailable and
  connected GitHub tools cannot upload LFS objects. Existing manuscripts need a
  separate revision to incorporate these held-out findings.
