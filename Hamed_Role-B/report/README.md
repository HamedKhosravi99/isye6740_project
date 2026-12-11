# Role B report (TMLR format)

`main.tex` is the Role B write-up in the TMLR preprint style (`tmlr.sty`, `tmlr.bst`,
`fancyhdr.sty`), with `references.bib` and the figures in `figures/`.

```bash
cd Hamed_Role-B/report && latexmk -pdf main.tex
```

- `scripts/make_figures.py` draws every figure from the stored files in `Hamed_Role-B/results/`.
- `scripts/metric_grid.py` computes Table 4 (every metric, nearest vs own, Holm over 30 tests)
  with the shared scorer and writes `Hamed_Role-B/results/test_metric_grid.csv`.
  `scripts/h5shim.py` lets the shared loader read the ERA5 file with h5py where xarray has no
  netCDF engine; run it as `PYTHONPATH=Hamed_Role-B/report/scripts:. python3 Hamed_Role-B/report/scripts/metric_grid.py`.
