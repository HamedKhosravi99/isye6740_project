# Role B — compute report

Universal settings: parameter count, training time, hardware. HTCondor jobs ran on the ISyE pool (Linux x86-64 execution nodes; wall time from start to end of the final, successful execution); the first three stages ran on a laptop before the move.

Recorded CPU time on ISyE: **at least 68.8 CPU-hours** (jobs that were disconnected and reconnected by HTCondor report no usage; those cells are empty).

## Jobs

| stage                                        | host                            |   cpus |   wall_min |   cpu_hours |   peak_memory_gb |
|:---------------------------------------------|:--------------------------------|-------:|-----------:|------------:|-----------------:|
| LightGBM tuning + seeds, validation          | laptop (Apple, 10 cores, 16 GB) |      6 |       26.6 |      nan    |            nan   |
| LightGBM horizons, validation                | laptop (Apple, 10 cores, 16 GB) |      6 |       36.6 |      nan    |            nan   |
| TabICL settings + own vs nearest, validation | laptop (Apple, 10 cores, 16 GB) |      1 |       38   |      nan    |            nan   |
| test analysis (08c)                          | isye-castle (24 cores, 62 GB)   |      8 |       24.2 |      nan    |            nan   |
| explore: XGBoost                             | isye-castle (24 cores, 62 GB)   |      8 |       13   |      nan    |            nan   |
| explore: CatBoost                            | isye-castle (24 cores, 62 GB)   |      8 |        9.2 |      nan    |            nan   |
| explore: quantile LightGBM                   | isye-castle (24 cores, 62 GB)   |      8 |        6.3 |      nan    |            nan   |
| explore: NGBoost                             | isye-castle (24 cores, 62 GB)   |      2 |       97.9 |      nan    |            nan   |
| explore: analysis                            | isye-castle (24 cores, 62 GB)   |      4 |        5   |      nan    |            nan   |
| shared-package tests                         | isye-c1716                      |      4 |        0.8 |        0.01 |              0.1 |
| random forest, validation                    | isye-c1726                      |     16 |      107.8 |       26.93 |              3.9 |
| fit diagnostics                              | isye-c1716                      |     16 |        7.2 |        1.69 |              3.2 |
| RQ4 fold models                              | isye-hpc0458                    |     16 |       22.1 |        5.59 |              1.8 |
| N2 G-methods, validation                     | isye-c1716                      |      4 |        3.8 |        0.08 |              0.4 |
| N2 TabICL, validation                        | isye-c1716                      |      4 |       97.8 |        6.04 |              1.7 |
| test: freeze                                 | isye-hpc0421                    |      1 |        0.3 |        0    |              0.1 |
| test: LightGBM                               | isye-c1716                      |     16 |       16.1 |        3.7  |              3.2 |
| test: random forest                          | isye-hpc0468                    |     16 |      100.6 |      nan    |            nan   |
| test: RQ4                                    | isye-hpc0405                    |      4 |        0.6 |        0    |            nan   |
| test: N2 G-methods                           | isye-hpc0405                    |      4 |        6.6 |      nan    |            nan   |
| test: TabICL seed 0                          | isye-hpc0458                    |      4 |       70   |        4.06 |              4.9 |
| test: TabICL seed 1                          | isye-hpc0405                    |      4 |       55   |      nan    |            nan   |
| test: TabICL seed 2                          | isye-c1716                      |      4 |       28.2 |        1.86 |              4.2 |
| test: N2 TabICL fold 0                       | isye-hpc0405                    |      4 |       54.8 |      nan    |            nan   |
| test: N2 TabICL fold 1                       | isye-hpc1231-3                  |      4 |       81.9 |        4.27 |              1.6 |
| test: N2 TabICL fold 2                       | isye-hpc1231-3                  |      4 |       68.5 |        3.6  |              1.7 |
| test: N2 TabICL fold 3                       | isye-hpc1219                    |      4 |      122.3 |        6.16 |              1.9 |
| test: N2 TabICL fold 4                       | isye-hpc0466                    |      4 |       81.8 |        4.79 |              1.8 |
| test: N2 assemble                            | isye-hpc0531                    |      1 |        0.5 |        0    |              0.9 |

## Model sizes (6 h)

| model         | variant       | head   | size                                                                  |
|:--------------|:--------------|:-------|:----------------------------------------------------------------------|
| LightGBM      | nearest       | amount | 311 trees × ≤ 63 leaves (≤ 19,593 leaf values)                        |
| LightGBM      | nearest       | occ    | 188 trees × ≤ 31 leaves (≤ 5,828 leaf values)                         |
| LightGBM      | own           | amount | 323 trees × ≤ 63 leaves (≤ 20,349 leaf values)                        |
| LightGBM      | own           | occ    | 165 trees × ≤ 63 leaves (≤ 10,395 leaf values)                        |
| LightGBM      | upwind        | amount | 141 trees × ≤ 255 leaves (≤ 35,955 leaf values)                       |
| LightGBM      | upwind        | occ    | 114 trees × ≤ 255 leaves (≤ 29,070 leaf values)                       |
| random forest | nearest       | amount | 200 trees, max_features 0.3, min_samples_leaf 20 (≤ 2,020,000 leaves) |
| random forest | nearest       | occ    | 200 trees, max_features 0.3, min_samples_leaf 20 (≤ 2,020,000 leaves) |
| random forest | own           | amount | 200 trees, max_features 0.3, min_samples_leaf 20 (≤ 2,020,000 leaves) |
| random forest | own           | occ    | 200 trees, max_features 0.3, min_samples_leaf 20 (≤ 2,020,000 leaves) |
| random forest | upwind        | amount | 200 trees, max_features 0.3, min_samples_leaf 20 (≤ 2,020,000 leaves) |
| random forest | upwind        | occ    | 200 trees, max_features 0.3, min_samples_leaf 20 (≤ 2,020,000 leaves) |
| TabICL        | own / nearest | occ    | 27.6 M parameters, pretrained and frozen; context 4 000 rows          |
| TabICL        | own / nearest | amount | 28.5 M parameters, pretrained and frozen; context 4 000 rows          |
