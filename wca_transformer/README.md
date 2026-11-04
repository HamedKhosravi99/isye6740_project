# Role C: WCA Transformer

Code only; training outputs live in Google Drive: `My Drive/ISYE6740 Transformer`.
Run the notebook `notebooks/run_colab.ipynb` from this branch in Colab. A T4 GPU is
recommended for the experiment matrix; CPU is supported but a full sweep may take
considerably longer. No training or smoke runs were performed during preparation.

## Design

72 hourly tokens per county, eight input channels, shared two-layer temporal
transformer, final-token pooling, own static/time features, one residual spatial
attention block, and the existing shared hurdle head. Defaults: width 64, four
heads, dropout 0.1, batch eight origins. No county-ID embeddings or climatology.
Own control uses self-only attention, LayerNorm and own inputs throughout; no
across-county normalization. We process all counties together for batching only.

Variants: `own`, `spatial` (content only), `isotropic` (learned distance bias),
`upwind` (content plus log shared wind adjacency), `wca` (learned along/cross/total
distance bias, one output per head). Distances divided by 100 km. Negative along
means upwind. Wind is observed at the forecast origin, not throughout the input
window. Calm winds follow the shared helper. Zero fixed-kernel entries are hard
masked; with content scores, resulting attention is not exactly the kernel.
Spatial attention has statewide support in learned variants; fixed upwind support
is the shared 100-km kernel. Thus the fixed-vs-learned contrast also changes support;
it is not solely a test of learning kernel weights. Bias plots are diagnostics,
not evidence of causal transport. The MLP and spatial projections are present in
all variants to keep the scaffolding uniform, even where parameters are unused.

## Experiments

1. Screen all five variants at H=6, seed=0, identical default config. Development
   uses rotating stride=6 train origins; validation always uses all origins.
2. Optional tuning must use equal trial budgets per variant/control. Store each
   configuration as a new JSON file; output identities include its contents.
   Suggested common grid: lr 1e-4/3e-4, dropout .1/.2. Do not tune on 2022.
3. Choose one headline spatial variant using validation county-mean RMSE; report
   AUROC, AUPRC, Brier too. Run it and own control with seeds 0,1,2.
4. Repeat that pair at H=1,3,12,24 with seeds 0,1,2.
5. Run the pair on five spatial folds at H=6 (seed=0 initially). Pass the same
   `--fold` when training and evaluating. Train/early-stop only on training
   counties; held-out/buffer inputs remain available, labels excluded from loss.
6. Freeze all choices, then run `--evaluate` for test_common. Do not use test
   outputs to choose models. No train+validation refit. Compare using shared
   `score`/`compare`; headline comparisons average seed metrics and use paired
   weekly bootstrap. Apply Holm to declared contrasts.

Start with this fixed configuration rather than an automatic large sweep.
Training uses BCE plus branch amount squared error (weight .1); early stopping
uses mean of per-county RMSE, patience seven, at most 40 epochs. No AMP by default.
Reduce batch_size to 4 or 2 if needed; preserve the same setting for comparisons.
Resume the identical config/run directory. Epoch checkpoints include optimizer and
random states; a disconnect mid-epoch repeats that epoch. Do not run the same run
identity concurrently. Drive writes use a temporary file then replacement; Google
Drive synchronization itself is not a transactional storage guarantee.

## Commands (repository root)

```bash
python -m wca_transformer.train --output '/content/drive/MyDrive/ISYE6740 Transformer' --variant wca
# After model selection is frozen, same arguments plus:
python -m wca_transformer.train --output '/content/drive/MyDrive/ISYE6740 Transformer' --variant wca --evaluate
```

Training auto-resumes `last.pt`, saves `best.pt`, per-epoch JSONL timings,
hardware/parameter metadata and full validation prediction files plus scores.
Fold evaluations save `spatial-piece.parquet`. Combine exactly five pieces with
`python -m wca_transformer.assemble_spatial --pieces <five paths> --horizon 6
--variant wca --seed 0 --output <Drive directory>`; shared validation rejects
missing or duplicated rows. Fold pieces are not individually comparable scores.

The notebook records the source commit in Drive. Keep its manifest with results.
Checkpoints are trusted pickle-based PyTorch artifacts: load only your own files.

## Return to GitHub after training

Keep checkpoints and detailed logs in Drive. Bring back experiment/hardware
manifests, summary metrics, selected figures and required complete val,
test_common and assembled spatial prediction files. Prediction files belong in
`results/preds/` via Git LFS, not ordinary Git blobs. Preserve the source commit,
config and seed for every result. Results can be imported through the connected
Drive account when available, or from a downloaded results bundle; access to the
Colab-mounted Drive is not automatically access from this chat. Cold-start
adaptation is a later coordinated extension with role B, not included here.

## Validation status

Prepared without executing model training, per request. Python syntax and notebook
structure checked locally. Runtime behavior, GPU memory and predictive performance
remain unverified until the first real run. Existing shared tests should be run
in the prepared Colab environment before launching experiments.
