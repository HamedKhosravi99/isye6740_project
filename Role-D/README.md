# Role D — graph neural networks

An LSTM encodes each county's last 72 hours; two residual graph layers then mix the counties;
the shared hurdle head gives `p_occ` and `mu_total`. The four variants differ only in the
matrix A that says which counties a county listens to (`model.py`):

| variant | A | |
|---|---|---|
| `own` | I | no-space control — the identity-adjacency version of every graph model |
| `gcn` | D^-½ (A_dist + I) D^-½ | fixed, isotropic: Gaussian distance weights, ≤ 100 km |
| `gcn-wind` | rownorm(W_t + I) | fixed, directed: the shared upwind kernel, rebuilt every hour from the wind |
| `gat` | softmax_j aᵀ LeakyReLU(W_l z_i + W_r z_j) | learned per sample (GATv2 scoring), 4 heads, counties ≤ 100 km |

Settings are frozen in `configs/frozen.json` (borrowed from the team transformer, identical for
every variant, nothing tuned on test); early stopping on validation. 70 k parameters (GAT 79 k).

```bash
python Role-D/train.py --variant all --horizon 6 --seed 0 [--fold=k]   # GPU: ~1 s/epoch
python Role-D/score_gnn.py 6            # shared scorer, paired block bootstrap, Holm
python Role-D/assemble_spatial.py       # RQ3: five held-out latitude bands → split="spatial"
python Role-D/export_graphs.py          # one county's row of A under each graph (slides)
```

Runs: HTCondor GPU slots (RTX 5090, CUDA 12.8 torch in `.venv-gpu` on the ISyE home) via
`condor/train_gpu.sub` and `condor/train_gpu_multi.sub`; checkpoints every epoch under
`Role-D/runs/` in the home directory. Prediction files: `results/preds/gnn_*`.
Results: `results/` (`gnn_scores_H*.csv`, `gnn_compare_H*.csv`, `gnn_spatial_holdout.csv`,
`gat_vs_team_H6.csv`).
