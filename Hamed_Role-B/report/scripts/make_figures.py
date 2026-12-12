"""Figures for the Role B report, drawn from the result files only (no model is refitted).

    python3 Hamed_Role-B/report/scripts/make_figures.py

Writes Hamed_Role-B/report/figures/*.pdf.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "Hamed_Role-B" / "results"
OUT = ROOT / "Hamed_Role-B" / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GREY, DARK = "#0072B2", "#E69F00", "#9AA3AB", "#1B2A38"
SKY, VERM = "#56B4E9", "#D55E00"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "axes.titleweight": "bold",
})
HORIZONS = [1, 3, 6, 12, 24]


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 1. neighbour sets on a map
def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def fig_neighbours(county="Bibb", when="2022-01-16 12:00", tau=6, k=5):
    st = pd.read_parquet(ROOT / "data" / "spatial" / "static.parquet")
    lat, lon, cell = st["lat"].to_numpy(), st["lon"].to_numpy(), st["cell"].to_numpy()
    _, first = np.unique(cell, return_index=True)
    reps = np.sort(first)
    nbr = np.load(ROOT / "data" / "spatial" / "nbr_idx.npy")
    c = int(st.index[st["name"] == county][0])

    with h5py.File(ROOT / "ER5_data" / "georgia_county_2020_2022.nc", "r") as f:
        t = pd.Timestamp("1959-01-01") + pd.to_timedelta(f["time"][:], unit="h")
        i = int(np.where(t == pd.Timestamp(when))[0][0])
        u = np.array(f["10m_u_component_of_wind"][i - tau + 1:i + 1, c]).mean()
        v = np.array(f["10m_v_component_of_wind"][i - tau + 1:i + 1, c]).mean()
    up_lat = lat[c] - tau * 3600 * v / 111_320.0
    up_lon = lon[c] - tau * 3600 * u / (111_320.0 * np.cos(np.radians(lat[c])))
    d = haversine(up_lat, up_lon, lat[reps], lon[reps])
    d[cell[reps] == cell[c]] = np.inf
    upw = reps[np.argsort(d, kind="stable")[:k]]

    fig, ax = plt.subplots(figsize=(3.4, 3.6))
    ax.scatter(lon[reps], lat[reps], s=10, color=GREY, alpha=0.55, lw=0, zorder=1)
    ax.scatter(lon[nbr[c]], lat[nbr[c]], s=70, facecolor="none", edgecolor=ORANGE, lw=1.8,
               zorder=3, label="nearest 5")
    ax.scatter(lon[upw], lat[upw], s=70, facecolor="none", edgecolor=BLUE, lw=1.8, ls="--",
               zorder=3, label="upwind 5")
    ax.scatter([lon[c]], [lat[c]], s=55, color=DARK, zorder=4, label=f"county $c$ ({county})")
    ax.scatter([up_lon], [up_lat], marker="x", s=45, color=BLUE, lw=1.6, zorder=4,
               label=r"upstream point $u$")
    ax.annotate("", xy=(lon[c], lat[c]), xytext=(up_lon, up_lat),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2), zorder=2)
    ax.set_aspect(1 / np.cos(np.radians(32.6)))
    ax.set_xlabel("longitude (°E)")
    ax.set_ylabel("latitude (°N)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False,
              handletextpad=0.3, columnspacing=1.0)
    save(fig, "neighbours_map")
    return dict(county=county, when=when, speed=float(np.hypot(u, v)), u=float(u), v=float(v),
                shift_km=float(haversine(lat[c], lon[c], up_lat, up_lon)))


# ---------------------------------------------------------------- 2. space and direction by horizon
def fig_space_direction():
    f = pd.read_csv(RES / "test_family1_space.csv")
    f = f[f["model"] == "lgbm"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
    for ax, metric, label in zip(axes, ["brier", "rmse"], ["Brier score", "RMSE (mm)"]):
        for contrast, color, marker, name in [
                ("nearest - own", ORANGE, "o", "nearest − own (value of space)"),
                ("upwind - nearest", BLUE, "s", "upwind − nearest (value of direction)")]:
            g = f[(f["contrast"] == contrast) & (f["metric"] == metric)].sort_values("horizon")
            x = np.log(g["horizon"].to_numpy()) + (0.04 if contrast.startswith("up") else -0.04)
            ax.errorbar(x, g["diff"], yerr=[g["diff"] - g["ci_low"], g["ci_high"] - g["diff"]],
                        fmt=marker + "-", color=color, ms=4, lw=1.3, capsize=2.5, label=name)
        ax.axhline(0, color=DARK, lw=0.8)
        ax.set_xticks(np.log(HORIZONS), [str(h) for h in HORIZONS])
        ax.set_xlabel("lead time (hours)")
        ax.set_ylabel(f"change in {label}")
        ax.set_title(("(a) " if metric == "brier" else "(b) ") + label, fontweight="normal")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False)
    fig.tight_layout(w_pad=2.0)
    save(fig, "space_direction")


# ---------------------------------------------------------------- 3. how boosting fits
def fig_boosting():
    g = pd.read_csv(RES / "fit_train_val_gap.csv")
    lc = pd.read_csv(RES / "fit_learning_curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
    ax = axes[0]
    d = g[g["variant"] == "own"]
    best = int(d["best_iteration"].iloc[0])
    ax.plot(d["iteration"], d["train_logloss"], color=DARK, lw=1.5, label="training")
    ax.plot(d["iteration"], d["val_logloss"], color=ORANGE, lw=1.5, label="validation")
    ax.axvline(best, color=GREY, ls="--", lw=1)
    ax.annotate(f"early stop: {best} trees", xy=(best, 0.27), xytext=(best - 6, 0.27),
                ha="right", fontsize=8, color=DARK)
    ax.set_xlabel("number of trees (boosting rounds)")
    ax.set_ylabel("log loss")
    ax.set_title("(a) Training and validation loss, own history, 6 h", fontweight="normal")
    ax.legend(frameon=False, loc="upper right")
    ax = axes[1]
    for v, color, marker, name in [("own", DARK, "o", "own history"),
                                   ("nearest", ORANGE, "s", "+ nearest 5"),
                                   ("upwind", BLUE, "^", "+ upwind 5")]:
        d = lc[lc["variant"] == v].sort_values("train_origins")
        ax.plot(d["train_origins"], d["brier"], marker=marker, color=color, ms=4, lw=1.3,
                label=name)
    ax.set_xscale("log")
    ax.set_xlabel("training forecast hours (log scale)")
    ax.set_ylabel("validation Brier score")
    ax.set_title("(b) Learning curves, 6 h", fontweight="normal")
    ax.legend(frameon=False)
    fig.tight_layout(w_pad=2.0)
    save(fig, "boosting_fit")


# ---------------------------------------------------------------- 4. calibration and extremes
def fig_calibration():
    rel = pd.read_csv(RES / "fit_reliability_val.csv")
    res = pd.read_csv(RES / "fit_residual_by_intensity_val.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
    for m, color, marker, name in [("lgbm_own", DARK, "o", "LightGBM, own"),
                                   ("lgbm_nearest", ORANGE, "s", "LightGBM, nearest"),
                                   ("rf_nearest", SKY, "^", "forest, nearest"),
                                   ("tabicl_nearest", VERM, "D", "TabICL, nearest")]:
        d = rel[rel["model"] == m]
        ax.plot(d["mean_p"], d["observed"], marker=marker, color=color, ms=3.5, lw=1.1,
                label=name)
    ax.set_xlabel("forecast probability")
    ax.set_ylabel("observed frequency")
    ax.set_title("(a) Reliability, 6 h, validation", fontweight="normal")
    ax.legend(frameon=False, loc="upper left", fontsize=7, handlelength=1.5)
    ax = axes[1]
    for m, color, marker, name in [("lgbm_own", DARK, "o", "LightGBM, own"),
                                   ("lgbm_nearest", ORANGE, "s", "LightGBM, + nearest")]:
        d = res[res["model"] == m].sort_values("decile")
        ax.plot(d["mean_observed"], d["mean_error"], marker=marker, color=color, ms=3.5, lw=1.2,
                label=name)
    ax.axhline(0, color=DARK, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("observed 6-hour total, decile mean (mm)")
    ax.set_ylabel("forecast − observed (mm)")
    ax.set_title("(b) Amount error by rain intensity", fontweight="normal")
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout(w_pad=2.0)
    save(fig, "calibration_extremes")


# ---------------------------------------------------------------- 5. cold start
def fig_coldstart():
    f = pd.read_csv(RES / "test_family2_coldstart.csv")
    lv = {}
    for _, r in f.iterrows():
        a, b = [s.strip() for s in r["contrast"].split("-")]
        lv[(a, r["K"])] = r["brier_a"]
        lv[(b, r["K"])] = r["brier_b"]
    K = [24, 72, 168]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for m, color, marker, name in [("G0", DARK, "o", "G0: zero-shot"),
                                   ("G1'", SKY, "^", "G1$'$: shifted"),
                                   ("G1", ORANGE, "s", "G1: fine-tuned"),
                                   ("T1", VERM, "D", "T1: TabICL in context")]:
        ax.plot(K, [lv[(m, k)] for k in K], marker=marker, color=color, ms=4, lw=1.3, label=name)
    ax.set_xscale("log")
    ax.set_xticks(K, ["24", "72", "168"])
    ax.minorticks_off()
    ax.set_xlabel("labelled hours $K$ at the new county")
    ax.set_ylabel("Brier score, 6 h")
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.62))
    save(fig, "coldstart")


# ---------------------------------------------------------------- 0. data understanding
def fig_eda():
    """(a) Correlation of hourly values between two counties against their separation;
    (b) share of forecasts with a rain event (Y > H/6 mm) by lead time."""
    with h5py.File(ROOT / "ER5_data" / "georgia_county_2020_2022.nc", "r") as f:
        lat, lon = f["latitude"][:], f["longitude"][:] - 360.0
        t = pd.Timestamp("1959-01-01") + pd.to_timedelta(f["time"][:], unit="h")
        series = {name: np.array(f[var][:]) for name, var in
                  [("rain", "total_precipitation"), ("cloud cover", "total_cloud_cover"),
                   ("temperature", "2m_temperature")]}
    D = haversine(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    iu = np.triu_indices(len(lat), 1)
    bins = np.array([0, 25, 50, 100, 150, 200, 300, 500])
    mid = (bins[:-1] + bins[1:]) / 2
    corr = {}
    for name, x in series.items():
        c, d = np.corrcoef(x.T)[iu], D[iu]
        corr[name] = [c[(d >= a) & (d < b)].mean() for a, b in zip(bins[:-1], bins[1:])]

    tp = np.clip(series["rain"], 0, None) * 1000.0
    cs = np.vstack([np.zeros((1, tp.shape[1])), np.cumsum(tp, 0)])
    n, year = len(tp), t.year.to_numpy()
    rate = {"2020–2021": [], "2022": []}
    for h in HORIZONS:
        z = (cs[1 + h:n + 1] - cs[1:n + 1 - h]) > h / 6     # total over the next h hours
        yr = year[:n - h]
        rate["2020–2021"].append(z[yr <= 2021].mean() * 100)
        rate["2022"].append(z[yr == 2022].mean() * 100)

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"wspace": 0.35})
    for name, color, marker in [("temperature", GREY, "s"), ("cloud cover", SKY, "^"),
                                ("rain", BLUE, "o")]:
        a.plot(mid, corr[name], marker=marker, color=color, ms=4, lw=1.4, label=name)
    a.set_xlabel("distance between the two counties (km)")
    a.set_ylabel("correlation of hourly values")
    a.set_ylim(0, 1.05)
    a.set_title("(a) Rain is local", loc="left")
    a.legend(frameon=False, loc="lower left")
    x = np.arange(len(HORIZONS))
    for k, (lab, color) in enumerate([("2020–2021", GREY), ("2022", BLUE)]):
        b.bar(x + (k - 0.5) * 0.38, rate[lab], width=0.38, color=color, label=lab)
    b.set_xticks(x, [f"{h} h" for h in HORIZONS])
    b.set_xlabel("lead time $H$")
    b.set_ylabel("rain events (%)")
    b.set_title("(b) Rain events by lead time", loc="left")
    b.legend(frameon=False, loc="upper left")
    save(fig, "eda")
    return {k: np.round(v, 3).tolist() for k, v in corr.items()}, \
        {k: np.round(v, 1).tolist() for k, v in rate.items()}


if __name__ == "__main__":
    print(fig_eda())
    print(fig_neighbours())
    fig_space_direction()
    fig_boosting()
    fig_calibration()
    fig_coldstart()
    print(sorted(p.name for p in OUT.glob("*.pdf")))
