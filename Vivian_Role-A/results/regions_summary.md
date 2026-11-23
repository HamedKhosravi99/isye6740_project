## Regions at K = 9

| method | ari_vs_noaa | pieces | val_r2 | train_r2 | stability | smallest_region |
|---|---|---|---|---|---|---|
| noaa | 1.000 | 9 | 0.557 | 0.584 |  | 9 |
| spectral | 0.419 | 9 | 0.603 | 0.646 | 0.819 | 9 |
| eof-kmeans | 0.399 | 9 | 0.615 | 0.665 | 0.798 | 14 |
| eof-gmm | 0.410 | 9 | 0.600 | 0.656 | 0.753 | 12 |
| ward | 0.387 | 9 | 0.602 | 0.652 | 0.651 | 9 |
| geo-kmeans | 0.494 | 10 | 0.604 | 0.649 |  | 12 |

## Agreement between methods (adjusted Rand index)

|  | noaa | spectral | eof-kmeans | eof-gmm | ward | geo-kmeans |
|---|---|---|---|---|---|---|
| noaa | 1.00 | 0.42 | 0.40 | 0.41 | 0.39 | 0.49 |
| spectral | 0.42 | 1.00 | 0.66 | 0.54 | 0.48 | 0.62 |
| eof-kmeans | 0.40 | 0.66 | 1.00 | 0.70 | 0.62 | 0.56 |
| eof-gmm | 0.41 | 0.54 | 0.70 | 1.00 | 0.62 | 0.55 |
| ward | 0.39 | 0.48 | 0.62 | 0.62 | 1.00 | 0.53 |
| geo-kmeans | 0.49 | 0.62 | 0.56 | 0.55 | 0.53 | 1.00 |

## Seasons

| season | n_hours | corr_100_150km | efold_km | eof1_share | eof1to3_share | n_eofs_for_80pct | ari_vs_noaa | pieces | val_r2_all_year |
|---|---|---|---|---|---|---|---|---|---|
| all | 12724 | 0.709 | 239.716 | 0.573 | 0.797 | 4 | 0.419 | 9 | 0.603 |
| DJF | 3104 | 0.787 | 223.334 | 0.629 | 0.884 | 2 | 0.391 | 10 | 0.606 |
| MAM | 3151 | 0.731 | 259.723 | 0.599 | 0.823 | 3 | 0.320 | 10 | 0.571 |
| JJA | 3175 | 0.547 | 176.676 | 0.427 | 0.656 | 7 | 0.346 | 9 | 0.578 |
| SON | 3294 | 0.753 | 306.058 | 0.627 | 0.826 | 3 | 0.537 | 9 | 0.598 |

## Agreement between seasonal maps (adjusted Rand index)

|  | DJF | MAM | JJA | SON |
|---|---|---|---|---|
| DJF | 1.00 | 0.46 | 0.54 | 0.59 |
| MAM | 0.46 | 1.00 | 0.32 | 0.42 |
| JJA | 0.54 | 0.32 | 1.00 | 0.49 |
| SON | 0.59 | 0.42 | 0.49 | 1.00 |

Learned regions offered to D and E: **eof-kmeans**.
