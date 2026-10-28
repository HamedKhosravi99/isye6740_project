"""Which variable should we predict, and does the spatial structure matter?

Reproduces every number in ER5_data/PROPOSED_TASK.md.  Runs in a few minutes on a
laptop.

    python src/task_diagnostics.py
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
NC = ROOT / "ER5_data" / "georgia_county_2020_2022.nc"
TEST_YEAR = 2022
H = 6                      # forecast horizon, hours
LAGS = [0, 1, 2, 3, 6, 12, 24]
MAXLAG = max(LAGS)
RAIN_MM = 1.0              # occurrence threshold over the next H hours
N_NEIGHBOURS = 8
N_USE = 5          # neighbours actually used as features
OTHER = ["2m_temperature", "total_cloud_cover", "total_column_water_vapour",
         "mean_sea_level_pressure", "10m_u_component_of_wind",
         "10m_v_component_of_wind"]


def haversine_matrix(lat, lon):
    R = 6371.0
    la, lo = np.radians(lat), np.radians(lon)
    a = (np.sin((la[:, None] - la[None, :]) / 2) ** 2
         + np.cos(la)[:, None] * np.cos(la)[None, :]
         * np.sin((lo[:, None] - lo[None, :]) / 2) ** 2)
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def main():
    ds = xr.open_dataset(NC)
    t = pd.DatetimeIndex(ds.time.values)
    lat, lon = ds.latitude.values, ds.longitude.values - 360   # 0-360 -> -180..180
    D = haversine_matrix(lat, lon)
    nbr = np.argsort(D, axis=1)[:, 1:N_NEIGHBOURS + 1]
    n_cty = len(lat)

    # ---------------------------------------------------- 1. temporal difficulty
    print("=" * 74)
    print("1. PERSISTENCE R^2 BY HORIZON  (is the task trivial?)")
    print("=" * 74)
    hs = (1, 3, 6, 12, 24, 48, 72)
    print(f"{'variable':28s}" + "".join(f"{f'+{h}h':>8s}" for h in hs))
    for v in ["2m_temperature", "total_precipitation", "total_cloud_cover",
              "10m_u_component_of_wind"]:
        a = ds[v].values
        row = f"{v:28s}"
        for h in hs:
            row += f"{1 - np.nanmean((a[h:] - a[:-h]) ** 2) / np.nanvar(a[h:]):8.3f}"
        print(row)

    print("\nclimatology (day-of-year x hour mean, fit on train, scored on test):")
    tr_t, te_t = t.year < TEST_YEAR, t.year == TEST_YEAR
    for v in ["2m_temperature", "total_precipitation", "total_cloud_cover"]:
        a = ds[v].values
        clim = pd.DataFrame(a[tr_t]).groupby([t[tr_t].dayofyear, t[tr_t].hour]).mean()
        pred = clim.reindex(pd.MultiIndex.from_arrays(
            [t[te_t].dayofyear, t[te_t].hour])).values
        ok = ~np.isnan(pred).any(1)
        print(f"  {v:28s} R^2 = {r2_score(a[te_t][ok].ravel(), pred[ok].ravel()):7.3f}")

    # ------------------------------------------------- 2. spatial decorrelation
    print("\n" + "=" * 74)
    print("2. SPATIAL CORRELATION VS SEPARATION  (is there a spatial problem?)")
    print("=" * 74)
    iu = np.triu_indices(n_cty, 1)
    bins = [0, 25, 50, 100, 150, 200, 300, 500]
    print(f"{'variable':24s}" + "".join(f"{f'{a}-{b}km':>11s}"
                                        for a, b in zip(bins[:-1], bins[1:])))
    for v in ["2m_temperature", "total_cloud_cover", "total_precipitation"]:
        c = np.corrcoef(ds[v].values.T)[iu]
        d = D[iu]
        row = f"{v:24s}"
        for a, b in zip(bins[:-1], bins[1:]):
            m = (d >= a) & (d < b)
            row += f"{c[m].mean():11.3f}" if m.sum() else f"{'-':>11s}"
        print(row)

    # ------------------------------------------- 3. does space help? (two tasks)
    TP = np.clip(ds["total_precipitation"].values, 0, None) * 1000      # mm/h
    T2 = ds["2m_temperature"].values
    OTH = {v: ds[v].values for v in OTHER}
    n = len(TP)
    # target at time i = total precipitation over (i, i+H]
    Ysum = np.vstack([TP[i + 1:i + 1 + H].sum(0) for i in range(n - H)])
    tt = t[MAXLAG:n - H]
    m_tr, m_te = tt.year < TEST_YEAR, tt.year == TEST_YEAR

    def feats(i, mode, base):
        f = []
        if "own" in mode:
            f += [base[MAXLAG - l:n - H - l, i] for l in LAGS]
        if "nbr" in mode:
            for j in nbr[i][:N_USE]:
                f += [base[MAXLAG - l:n - H - l, j] for l in (0, 1, 3, 6)]
        if "vars" in mode:
            for v in OTHER:
                f += [OTH[v][MAXLAG - l:n - H - l, i] for l in (0, 6)]
        return np.column_stack(f)

    print("\n" + "=" * 74)
    print(f"3a. TEMPERATURE +12h regression  (ridge, train<{TEST_YEAR}, test={TEST_YEAR})")
    print("=" * 74)
    for mode in ["own", "own+nbr", "nbr"]:
        P, Y = [], []
        for i in range(n_cty):
            # NB: build the list explicitly.  `A if c else [] + B` parses as
            # `A if c else ([] + B)`, which silently drops B whenever c is true.
            cols = []
            if "own" in mode:
                cols += [T2[MAXLAG - l:n - 12 - l, i] for l in LAGS]
            if "nbr" in mode:
                cols += [T2[MAXLAG - l:n - 12 - l, j]
                         for j in nbr[i][:N_USE] for l in (0, 3, 12)]
            F = np.column_stack(cols)
            y = T2[MAXLAG + 12:, i]
            s = t[MAXLAG + 12:]
            a, b = s.year < TEST_YEAR, s.year == TEST_YEAR
            P.append(Ridge(alpha=1.0).fit(F[a], y[a]).predict(F[b])); Y.append(y[b])
        print(f"  {mode:22s} R^2 = {r2_score(np.concatenate(Y), np.concatenate(P)):7.4f}")

    print("\n" + "=" * 74)
    print(f"3b. PRECIPITATION: total mm over next {H}h  (ridge)")
    print("=" * 74)
    for mode in ["own", "nbr", "own+nbr", "own+nbr+vars"]:
        P, Y = [], []
        for i in range(n_cty):
            F, y = feats(i, mode, TP), Ysum[MAXLAG:, i]
            P.append(Ridge(alpha=1.0).fit(F[m_tr], y[m_tr]).predict(F[m_te]))
            Y.append(y[m_te])
        P, Y = np.concatenate(P), np.concatenate(Y)
        print(f"  {mode:22s} R^2 = {r2_score(Y, P):7.4f}   RMSE = {np.sqrt(np.mean((Y-P)**2)):.3f} mm")
    pers = np.concatenate([Ysum[MAXLAG - H:len(Ysum) - H, i][m_te] for i in range(n_cty)])
    act = np.concatenate([Ysum[MAXLAG:, i][m_te] for i in range(n_cty)])
    print(f"  {'persistence':22s} R^2 = {r2_score(act, pers):7.4f}")

    print("\n" + "=" * 74)
    print(f"3c. PRECIPITATION occurrence: > {RAIN_MM} mm in next {H}h  (logistic)")
    print("=" * 74)
    for mode in ["own", "nbr", "own+nbr", "own+nbr+vars"]:
        P, Y = [], []
        for i in range(n_cty):
            F = feats(i, mode, TP)
            y = (Ysum[MAXLAG:, i] > RAIN_MM).astype(int)
            if y[m_tr].sum() < 10:
                continue
            mu, sd = F[m_tr].mean(0), F[m_tr].std(0) + 1e-9
            mdl = LogisticRegression(max_iter=600).fit((F[m_tr] - mu) / sd, y[m_tr])
            P.append(mdl.predict_proba((F[m_te] - mu) / sd)[:, 1]); Y.append(y[m_te])
        P, Y = np.concatenate(P), np.concatenate(Y)
        print(f"  {mode:22s} AUROC = {roc_auc_score(Y, P):.4f}   "
              f"AUPRC = {average_precision_score(Y, P):.4f}   base rate {Y.mean():.3f}")
    ds.close()
    print("\nSee ER5_data/PROPOSED_TASK.md for what follows from these numbers.")


if __name__ == "__main__":
    main()
