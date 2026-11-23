"""RQ1 — why precipitation rather than temperature? Evidence, plus the Phase 2 additions.

    python Vivian_Role-A/10_rq1.py

Uses 2020–21 only (statistics on the train split, skill on the validation weeks), so nothing
here touches the test year. Extends ER5_data/TARGET_ANALYSIS.md with the checks the plan asked
for:

  * temperature's spatial correlation on ANOMALIES (seasonal and diurnal cycle removed) — raw
    temperature is correlated across Georgia mostly because every county shares the calendar;
  * the seven duplicate county pairs dropped (one series per grid cell);
  * persistence skill by horizon for temperature (raw and anomaly) and precipitation;
  * what the five nearest cells add to a county's own history, for both variables;
  * precipitation autocorrelation at 1 / 3 / 6 / 12 / 24 h; zero fraction by season × hour;
  * wind rose — does weather arrive from a consistent direction?

Outputs: results/rq1_*.csv, figures/rq1_*.png.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import (FIGURES, RESULTS, Scaler, data, fit_ridge, harmonics, linear_predict, log,
                    spatial, train_hours)

BINS = [(20, 50), (50, 100), (100, 150), (150, 200), (200, 300), (300, 500)]
HS = (1, 3, 6, 12, 24)
SEASON_OF = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
             6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def anomaly(x: np.ndarray) -> np.ndarray:
    """x [T, n] minus its mean seasonal-diurnal cycle (harmonic regression on train hours)."""
    tr = train_hours()
    Hm = harmonics(data.raw()["time"])
    return x - Hm @ np.linalg.lstsq(Hm[tr], x[tr], rcond=None)[0]


def r2_by_county(pred, y, ref) -> float:
    """1 − SSE / SS around `ref` (the train mean), per county, then averaged."""
    return float((1 - ((y - pred) ** 2).sum(0) / ((y - ref) ** 2).sum(0)).mean())


def main():
    r = data.raw()
    tr, va = train_hours(), data.split_origins()["val"]
    reps = spatial.representatives()
    t2m = r["t2m"].astype(np.float64)
    tp = r["tp"].astype(np.float64)
    c = np.concatenate([np.zeros((1, tp.shape[1])), np.cumsum(tp, 0)])
    t2m_anom = anomaly(t2m)

    def total(o, h, back=False):                 # rain over (t, t+h], or (t−h, t] if back
        return c[o + 1] - c[o + 1 - h] if back else c[o + h + 1] - c[o + 1]

    # ---- 1. spatial correlation by distance (one series per grid cell)
    back6 = np.zeros_like(tp)
    back6[5:] = c[6:] - c[:-6]                   # rain over (t − 6, t] at every hour
    D = spatial.distance_km()[np.ix_(reps, reps)]
    iu = np.triu_indices(len(reps), 1)
    fields = {"temperature (raw)": t2m[tr][:, reps], "temperature (anomaly)": t2m_anom[tr][:, reps],
              "precipitation (6-h total)": total(tr, 6, back=True)[:, reps],
              "precipitation (6-h, log1p anomaly)": anomaly(np.log1p(back6))[tr][:, reps]}
    rows = []
    for name, X in fields.items():
        C = np.corrcoef(X.T)[iu]
        rows.append({"field": name, **{f"{a}-{b} km": C[(D[iu] >= a) & (D[iu] < b)].mean() for a, b in BINS}})
    corr = pd.DataFrame(rows)
    corr.to_csv(RESULTS / "rq1_spatial_correlation.csv", index=False)
    print(corr.round(3).to_string())

    # ---- 2. persistence skill by horizon (validation weeks; reference = train mean)
    rows = []
    for h in HS:
        rows.append({"horizon": h,
                     "temperature (raw)": r2_by_county(t2m[va], t2m[va + h], t2m[tr].mean(0)),
                     "temperature (anomaly)": r2_by_county(t2m_anom[va], t2m_anom[va + h], 0.0),
                     "precipitation (H-h total)": r2_by_county(total(va, h, back=True), total(va, h),
                                                               total(tr, h).mean(0))})
    pers = pd.DataFrame(rows)
    pers.to_csv(RESULTS / "rq1_persistence_r2.csv", index=False)
    print(pers.round(3).to_string())

    # ---- 3. what the nearest five cells add (pooled ridge; R² on validation)
    nbr = spatial.nearest(5)
    own_lags, nbr_lags = (0, 1, 2, 3, 6, 12, 24), (0, 1, 3, 6)

    def feats(x, o, which):
        cols = []
        if "own" in which:
            cols += [x[o - l] for l in own_lags]
        if "nbr" in which:
            cols += [x[o - l][:, nbr[:, j]] for l in nbr_lags for j in range(5)]
        return np.stack(cols, -1).reshape(-1, len(cols)).astype(np.float32)

    rows = []
    for var, x, target in (("temperature anomaly", t2m_anom, lambda o, h: t2m_anom[o + h]),
                           ("precipitation total", np.log1p(tp), lambda o, h: total(o, h))):
        for h in (6, 24):
            ytr, yva = target(tr, h), target(va, h)
            row = {"variable": var, "horizon": h}
            for which in ("own", "nbr", "own+nbr"):
                Xtr, Xva = feats(x, tr, which), feats(x, va, which)
                sc = Scaler(Xtr)
                b = fit_ridge(sc(Xtr), ytr.ravel())
                pred = linear_predict(sc(Xva), b).reshape(yva.shape)
                row[which] = r2_by_county(pred, yva, ytr.mean(0))
            row["gain from neighbours"] = row["own+nbr"] - row["own"]
            rows.append(row)
    nb = pd.DataFrame(rows)
    nb.to_csv(RESULTS / "rq1_neighbour_value.csv", index=False)
    print(nb.round(4).to_string())

    # ---- 4. autocorrelation of hourly series (train years, per cell, then averaged)
    def acf(x, lag):
        a, b = x[tr], x[tr - lag]
        a, b = a - a.mean(0), b - b.mean(0)
        return float(((a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))).mean())

    ac = pd.DataFrame([{"lag_h": l, "precipitation": acf(tp[:, reps], l),
                        "temperature (anomaly)": acf(t2m_anom[:, reps], l)} for l in HS])
    ac.to_csv(RESULTS / "rq1_autocorrelation.csv", index=False)
    print(ac.round(3).to_string())

    # ---- 5. zero fraction by season × UTC hour (train years)
    time = r["time"][tr]
    seas = np.array([SEASON_OF[m] for m in time.month])
    zero = pd.DataFrame({s: [float((tp[tr][(seas == s) & (time.hour == hh)] == 0).mean())
                             for hh in range(24)] for s in ("DJF", "MAM", "JJA", "SON")})
    zero.index.name = "utc_hour"
    zero.to_csv(RESULTS / "rq1_zero_fraction.csv")
    log(f"zero fraction overall {float((tp[tr] == 0).mean()):.3f}; by season "
        + ", ".join(f"{s} {zero[s].mean():.2f}" for s in zero))

    # ---- 6. wind rose (statewide mean 10 m wind, train years)
    u, v = (r[ch][tr].mean(1).astype(np.float64) for ch in ("u10", "v10"))
    speed = np.hypot(u, v)
    frm = (np.degrees(np.arctan2(-u, -v)) + 360) % 360                 # direction the wind blows FROM
    sector = ((frm + 11.25) // 22.5).astype(int) % 16
    wet = tp[tr].mean(1) > 0.1
    rose = pd.DataFrame({"sector_deg": np.arange(16) * 22.5,
                         "all_hours": np.bincount(sector, minlength=16) / len(sector),
                         "raining": np.bincount(sector[wet], minlength=16) / wet.sum()})
    rose.to_csv(RESULTS / "rq1_wind_rose.csv", index=False)
    rows = []
    for s in ("all", "DJF", "MAM", "JJA", "SON"):
        for cond, m in (("all hours", np.ones(len(u), bool)), ("raining", wet)):
            m = m & ((seas == s) if s != "all" else True)
            rows.append({"season": s, "hours": cond, "n": int(m.sum()),
                         "mean_from_deg": (np.degrees(np.arctan2(-u[m].mean(), -v[m].mean())) + 360) % 360,
                         "mean_speed_ms": speed[m].mean(),
                         "constancy": np.hypot(u[m].mean(), v[m].mean()) / speed[m].mean()})
    wind = pd.DataFrame(rows)
    wind.to_csv(RESULTS / "rq1_wind_direction.csv", index=False)
    print(wind.round(2).to_string())
    figures(corr, pers, zero, rose)


def figures(corr, pers, zero, rose):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plots import CAT, CMAP_SEQ, INK2, end_labels, style
    style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.2))
    mids = [f"{a}–{b}" for a, b in BINS]
    x = np.arange(len(BINS))
    keep = ["temperature (raw)", "temperature (anomaly)", "precipitation (6-h total)"]
    ends = []
    for name, col in zip(keep, CAT[:3]):
        y = corr.set_index("field").loc[name].to_numpy(float)
        a1.plot(x, y, color=col, marker="o", ms=5, mec="#fcfcfb", mew=1.2, label=name)
        ends.append(y[-1])
    a1.set_xticks(x), a1.set_xticklabels(mids), a1.set_ylim(0, 1.03), a1.set_xlim(-0.3, len(BINS) - 0.2)
    a1.set_xlabel("distance between grid cells (km)"), a1.set_ylabel("correlation")
    a1.set_title("Temperature barely decorrelates across Georgia; rain does")
    a1.legend(fontsize=8, loc="lower left")
    xs = np.arange(len(pers))
    for name, col in zip(["temperature (raw)", "temperature (anomaly)", "precipitation (H-h total)"], CAT[:3]):
        a2.plot(xs, pers[name], color=col, marker="o", ms=5, mec="#fcfcfb", mew=1.2, label=name)
    a2.axhline(0, color=INK2, lw=0.8)
    a2.set_xticks(xs), a2.set_xticklabels(pers["horizon"]), a2.set_ylim(-0.6, 1.03)
    a2.set_xlabel("horizon (h)"), a2.set_ylabel("R² of persistence (validation)")
    a2.set_title("Persistence nearly solves temperature at short range, not rain")
    a2.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURES / "rq1_temperature_vs_rain.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.3), subplot_kw={"projection": "polar"})
    for ax, col, ttl in zip(axes, ("all_hours", "raining"), ("All hours", "Hours with rain (state mean > 0.1 mm)")):
        ax.set_theta_zero_location("N"), ax.set_theta_direction(-1)
        ax.bar(np.radians(rose["sector_deg"]), 100 * rose[col], width=np.radians(22.5) * 0.86,
               color=CAT[0], edgecolor="#fcfcfb", linewidth=1.0)
        ax.set_xticks(np.radians(np.arange(0, 360, 45)))
        ax.set_xticklabels(["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
        ax.set_title(ttl, fontsize=9, loc="center", pad=12)
        ax.set_rlabel_position(112), ax.tick_params(labelsize=7)
    fig.suptitle("Where the 10 m wind blows from (% of hours, statewide mean, 2020–21)", fontsize=10,
                 x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIGURES / "rq1_wind_rose.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 2.6))
    im = ax.imshow(zero.T.to_numpy(), aspect="auto", cmap=CMAP_SEQ, vmin=0.1, vmax=0.8)
    ax.set_yticks(range(4)), ax.set_yticklabels(zero.columns)
    ax.set_xticks(range(0, 24, 3)), ax.set_xlabel("UTC hour (local = UTC − 5)")
    ax.grid(False)
    ax.set_title("Share of county-hours with exactly zero rain, by season and hour")
    fig.colorbar(im, ax=ax, pad=0.015).set_label("zero fraction")
    fig.savefig(FIGURES / "rq1_zero_fraction.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    log("figures written")


if __name__ == "__main__":
    main()
