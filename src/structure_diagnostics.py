"""Spatial regions and weather regimes in the Georgia ERA5 precipitation field.

Reproduces the numbers quoted for N4 in suggested-plan.md:
  1. how the spatial structure of 6-h precipitation changes with season
  2. whether weather regimes learned from the non-precipitation variables carry
     information about rain in the next 6 h

    python src/structure_diagnostics.py
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.cluster import SpectralClustering
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

NC = Path(__file__).resolve().parents[1] / "ER5_data" / "georgia_county_2020_2022.nc"
TEST_YEAR = 2022
N_REGIONS = 9          # NOAA divides Georgia into nine climate divisions
N_REGIMES = 8
H = 6                  # hours
RAIN_MM = 1.0
NON_PRECIP = ["2m_temperature", "2m_dewpoint_temperature", "10m_u_component_of_wind",
              "10m_v_component_of_wind", "mean_sea_level_pressure", "total_cloud_cover",
              "total_column_water_vapour"]
SEASONS = {"winter DJF": (12, 1, 2), "spring MAM": (3, 4, 5),
           "summer JJA": (6, 7, 8), "autumn SON": (9, 10, 11)}


def haversine(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    a = (np.sin((la[:, None] - la[None, :]) / 2) ** 2
         + np.cos(la)[:, None] * np.cos(la)[None, :] * np.sin((lo[:, None] - lo[None, :]) / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def main():
    ds = xr.open_dataset(NC)
    t = pd.DatetimeIndex(ds.time.values)
    D = haversine(ds.latitude.values, ds.longitude.values - 360)
    tp = np.clip(ds["total_precipitation"].values, 0, None) * 1000          # mm per hour
    n_cty = tp.shape[1]

    # ---------------------------------------------------------- 1. seasons
    x6 = pd.DataFrame(tp, index=t).resample("6h").sum()
    anom = x6 - x6.groupby([x6.index.month, x6.index.hour]).transform("mean")
    iu = np.triu_indices(n_cty, 1)
    band = (D[iu] >= 100) & (D[iu] < 150)
    print("=" * 72)
    print("1. SPATIAL STRUCTURE OF 6-H PRECIPITATION ANOMALIES, BY SEASON")
    print("=" * 72)
    maps = {}
    for name, months in SEASONS.items():
        X = anom[anom.index.month.isin(months)].values
        C = np.corrcoef(X.T)
        ev1 = PCA().fit(X).explained_variance_ratio_[0]
        maps[name] = SpectralClustering(N_REGIONS, affinity="precomputed",
                                        random_state=0).fit_predict(np.clip(C, 0, None))
        print(f"  {name}: correlation at 100-150 km = {C[iu][band].mean():.2f}   "
              f"leading EOF explains {ev1:.0%}")
    print(f"\n  agreement between seasonal {N_REGIONS}-region maps (adjusted Rand index):")
    names = list(maps)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            print(f"    {names[i]:11s} vs {names[j]:11s} {adjusted_rand_score(maps[names[i]], maps[names[j]]):.2f}")

    # ---------------------------------------------------------- 2. regimes
    S = np.hstack([ds[v].values for v in NON_PRECIP])
    tr = t.year < TEST_YEAR
    sc = StandardScaler().fit(S[tr])
    pca = PCA(20, random_state=0).fit(sc.transform(S[tr]))
    Z = pca.transform(sc.transform(S))
    gmm = GaussianMixture(N_REGIMES, covariance_type="full", random_state=0).fit(Z[tr])
    post = gmm.predict_proba(Z)
    regime = post.argmax(1)

    n = len(t)
    Y = np.vstack([tp[i + 1:i + 1 + H].sum(0) for i in range(n - H)])
    occ = Y > RAIN_MM
    print("\n" + "=" * 72)
    print(f"2. {N_REGIMES} WEATHER REGIMES FROM THE NON-PRECIPITATION VARIABLES (train years only)")
    print("=" * 72)
    print(f"  regime   share of hours   P(> {RAIN_MM:g} mm in next {H} h)")
    order = np.argsort([-occ[regime[:n - H] == k].mean() for k in range(N_REGIMES)])
    for k in order:
        m = regime[:n - H] == k
        print(f"    {k}         {m.mean():5.1%}            {occ[m].mean():.3f}")

    lags, maxlag = [0, 1, 3, 6], 6
    idx = np.arange(maxlag, n - H)
    trm, tem = t[idx].year < TEST_YEAR, t[idx].year == TEST_YEAR
    own = np.log1p(np.stack([tp[idx - l] for l in lags], -1))                 # [T, 159, 4]
    y = occ[idx]

    def score(with_regime):
        F = own if not with_regime else np.concatenate(
            [own, np.repeat(post[idx][:, None, :], n_cty, 1)], -1)
        Ftr, ytr = F[trm].reshape(-1, F.shape[-1]), y[trm].ravel()
        Fte, yte = F[tem].reshape(-1, F.shape[-1]), y[tem].ravel()
        sub = np.random.default_rng(0).choice(len(ytr), 600_000, replace=False)
        p = LogisticRegression(max_iter=500).fit(Ftr[sub], ytr[sub]).predict_proba(Fte)[:, 1]
        return roc_auc_score(yte, p), average_precision_score(yte, p)

    a0, a1 = score(False), score(True)
    print(f"\n  pooled logistic regression, > {RAIN_MM:g} mm in next {H} h, test {TEST_YEAR}:")
    print(f"    own history only             AUROC {a0[0]:.4f}   AUPRC {a0[1]:.4f}")
    print(f"    own history + regime probs   AUROC {a1[0]:.4f}   AUPRC {a1[1]:.4f}")
    ds.close()


if __name__ == "__main__":
    main()
