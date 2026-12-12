# Team report (TMLR format)

`main.tex` is the team report, "Spatiotemporal Rain Forecasting Across Georgia", in the TMLR
preprint style (`tmlr.sty`, `tmlr.bst`, `fancyhdr.sty`), with `references.bib` and the figures
in `figures/`. It follows CRISP-DM, the structure of the team deck's design slide:

| section | CRISP-DM phase | status |
|---|---|---|
| 1 Introduction, 2 Related work | business understanding | written, team-wide |
| 3 Study design | all six phases (Table 1) | written |
| 4 Data understanding | data understanding | written (Figure 1) |
| 5 Data preparation | data preparation | written (shared loader, splits, checks) |
| 6 Modeling | modeling | 6.2 tree ensembles written; 6.1, 6.3–6.5 for Roles A, C, D, E |
| 7 Evaluation | evaluation | 7.1 shared protocol and 7.3 tree ensembles written; 7.2, 7.4–7.6 for Roles A, C, D, E; 7.7 RQ answers once all are in |
| 8 Deployment | deployment | written; the recommendation waits for the combined results |
| 9 Discussion, 10 Conclusion | | tree-ensemble parts written; team parts once all are in |

Red bracketed notes in the PDF (`\teamnote{...}`) mark where each role adds its part. To hide
them all, change the `\teamnote` definition in the preamble to `\newcommand{\teamnote}[1]{}`.

```bash
cd Hamed_Role-B/report && latexmk -pdf main.tex
```

- `scripts/make_figures.py` draws every figure: Figure 1 from the ERA5 file, the others from the
  stored files in `Hamed_Role-B/results/`.
- `scripts/metric_grid.py` computes the every-metric table (nearest vs own, Holm over 30 tests)
  with the shared scorer and writes `Hamed_Role-B/results/test_metric_grid.csv`.
  `scripts/h5shim.py` lets the shared loader read the ERA5 file with h5py where xarray has no
  netCDF engine; run it as `PYTHONPATH=Hamed_Role-B/report/scripts:. python3 Hamed_Role-B/report/scripts/metric_grid.py`.
