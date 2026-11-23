"""Weather regimes: selection on validation, then the regime catalogue.

    python Vivian_Role-A/03_regimes.py            # selection grid + catalogue + figures
    python Vivian_Role-A/03_regimes.py --catalogue   # catalogue and figures only

A regime is a component of a Gaussian mixture fitted to the leading EOFs of the statewide
non-precipitation state (7 variables × 152 grid cells) at the forecast origin. Everything is
fitted on the train split; rain is never an input.

Selection (validation only). Grid: state = seasonal-diurnal anomalies or raw z-scores; 5, 10 or
20 EOFs; K = 4 … 16 regimes. Criterion: the validation Brier at 6 h of a pooled logistic
regression on the county's own RAIN history plus the regime probabilities — the setting in which
the regimes have to carry what the non-precipitation variables know. (Added to all of the
county's own variables the regimes change the Brier by less than its noise, so that cannot
choose between them; it is reported alongside.) Rule, fixed before looking at the test year:
the best (state, EOFs) pair, then the smallest K that reaches 90 % of that pair's largest gain —
regimes have to stay few enough to describe.

Outputs: results/regime_selection_val.csv, results/regime_selected.json,
results/regime_catalogue.csv, results/regime_transitions.csv, results/regime_seed_stability.csv,
artefacts/regimes.npz, figures/regime_*.png.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from common import (cell_position, ARTEFACTS, DEFAULT_CFG, FIGURES, RESULTS, S, STATE_CH, Scaler, cfg, data,
                    design, eofs, fit_logistic, global_features, linear_predict, log, read_json,
                    regimes, sigmoid, spatial, state_anomalies, train_hours, write_json)

MODES, N_STATE, KS = ("anom", "raw"), (5, 10, 20), (4, 6, 8, 10, 12, 16)
SHARE = 0.9


def val_brier(p, y, n_origins):
    """Brier per county, then averaged — the shared scorer's aggregation, without the bootstrap."""
    e = (p.reshape(n_origins, -1) - y.reshape(n_origins, -1)) ** 2
    return float(e.mean(0).mean())


def selection():
    o_tr, o_va = data.origins("train"), data.origins("val")
    sets = {}
    for name in ("rainonly", "own"):
        tr, va = design("train", 6, name), design("val", 6, name)
        sc = Scaler(tr["Xn"])
        sets[name] = (sc(tr["Xn"]), sc(va["Xn"]))
    ytr, yva = tr["y_occ"], va["y_occ"].astype(float)

    def fit_score(name, extra=None):
        Xtr, Xva = sets[name]
        if extra is not None:
            gs = Scaler(extra[o_tr])
            Xtr = np.concatenate([Xtr, np.repeat(gs(extra[o_tr]), 159, 0)], axis=1)
            Xva = np.concatenate([Xva, np.repeat(gs(extra[o_va]), 159, 0)], axis=1)
        return val_brier(sigmoid(linear_predict(Xva, fit_logistic(Xtr, ytr))), yva, len(o_va))

    base_rain, base_own = fit_score("rainonly"), fit_score("own")
    log(f"val Brier — own rain history only {base_rain:.5f}; all own variables {base_own:.5f}")
    rows = [{"mode": "-", "n_state": 0, "K": 0, "brier_rain_regime": base_rain,
             "brier_own_regime": base_own, "bic": np.nan, "wet_min": np.nan, "wet_max": np.nan}]
    for mode in MODES:
        for m in N_STATE:
            for K in KS:
                r = regimes(K, m, mode, 0)
                a, b = fit_score("rainonly", r["post"]), fit_score("own", r["post"])
                rows.append({"mode": mode, "n_state": m, "K": K, "brier_rain_regime": a,
                             "brier_own_regime": b, "bic": r["bic"],
                             "wet_min": r["wet"].min(), "wet_max": r["wet"].max()})
                log(f"{mode:4s} EOFs={m:2d} K={K:2d}  rain+regime {a:.5f}  own+regime {b:.5f}  "
                    f"P(rain) {r['wet'].min():.3f}–{r['wet'].max():.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "regime_selection_val.csv", index=False)
    g = df[df["K"] > 0]
    best_pair = g.loc[g["brier_rain_regime"].idxmin(), ["mode", "n_state"]]
    pair = g[(g["mode"] == best_pair["mode"]) & (g["n_state"] == best_pair["n_state"])]
    gain = base_rain - pair["brier_rain_regime"]
    K = int(pair.loc[gain >= SHARE * gain.max(), "K"].min())
    sel = {**DEFAULT_CFG, "mode": str(best_pair["mode"]), "n_state": int(best_pair["n_state"]),
           "n_regimes": K}
    row = pair[pair["K"] == K].iloc[0]
    write_json(RESULTS / "regime_selected.json", {
        "cfg": sel, "val_brier_rainonly": base_rain, "val_brier_own": base_own,
        "val_brier_rain_regime": float(row["brier_rain_regime"]),
        "val_brier_own_regime": float(row["brier_own_regime"]),
        "rule": "criterion: validation Brier at 6 h of a pooled logistic regression on the "
                "county's own rain history plus the regime probabilities (where the regimes "
                "must carry the non-precipitation information). Best (state, EOFs) pair by its "
                f"best value; then the smallest K that reaches {SHARE:.0%} of that pair's largest "
                "gain over rain history alone."})
    log(f"selected: {sel}")


def catalogue():
    c = cfg()
    K, m, mode = c["n_regimes"], c["n_state"], c["mode"]
    r = regimes(K, m, mode, c["gmm_seed"])
    post, hard = r["post"], r["hard"]
    tr = train_hours()
    time = data.raw()["time"]
    anom = state_anomalies()                                        # [T, 7, 152]
    reps = spatial.representatives()
    tp = data.raw()["tp"]
    _, tot6, occ6 = data.targets(tr, 6)
    _, tot24, occ24 = data.targets(tr, 24)
    htr = hard[tr]
    months = time[tr].month.to_numpy()
    season_of = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
    seas = np.array([season_of[x] for x in months])
    # transitions between consecutive train hours
    consec = np.flatnonzero(np.diff(tr) == 1)
    T = np.zeros((K, K))
    np.add.at(T, (htr[consec], htr[consec + 1]), 1)
    T = T / T.sum(1, keepdims=True)
    pd.DataFrame(T, index=[f"from_{k}" for k in range(K)],
                 columns=[f"to_{k}" for k in range(K)]).to_csv(RESULTS / "regime_transitions.csv")
    u, v = (data.raw()[ch][:, reps] for ch in ("u10", "v10"))
    rows = []
    for k in range(K):
        sel = htr == k
        a = anom[tr][sel].mean(0)                                   # [7, 152]
        ch = {name: a[i] for i, name in enumerate(STATE_CH)}
        um, vm = u[tr][sel].mean(), v[tr][sel].mean()
        rows.append({
            "regime": k, "share": sel.mean(),
            "p_rain_6h": occ6[sel].mean(), "mm_6h": tot6[sel].mean(),
            "p_rain_24h": occ24[sel].mean(),
            "raining_now": (tp[tr][sel] > 0.1).mean(),
            **{f"share_{s}": (seas[sel] == s).mean() for s in ("DJF", "MAM", "JJA", "SON")},
            "t2m_anom_C": ch["t2m"].mean(), "d2m_anom_C": ch["d2m"].mean(),
            "msl_anom_hPa": ch["msl"].mean(), "tcwv_anom_kgm2": ch["tcwv"].mean(),
            "tcc_anom": ch["tcc"].mean(),
            "wind_from_deg": (np.degrees(np.arctan2(-um, -vm)) + 360) % 360,
            "wind_speed_ms": float(np.hypot(um, vm)),
            "stay_prob_1h": T[k, k], "mean_run_h": 1.0 / max(1 - T[k, k], 1e-9)})
    cat = pd.DataFrame(rows)
    cat.to_csv(RESULTS / "regime_catalogue.csv", index=False)
    print(cat.round(3).to_string())

    # how much the labelling depends on the mixture's random start
    from sklearn.metrics import adjusted_rand_score
    stab = [{"seed": s, "ari_vs_seed0": adjusted_rand_score(htr, regimes(K, m, mode, s)["hard"][tr])}
            for s in (1, 2, 3, 4)]
    pd.DataFrame(stab).to_csv(RESULTS / "regime_seed_stability.csv", index=False)
    log("seed stability (ARI vs seed 0): " + ", ".join(f"{x['ari_vs_seed0']:.2f}" for x in stab))

    e = eofs("state", mode, max(m, 20))
    np.savez_compressed(ARTEFACTS / "regimes.npz", post=post, hard=hard.astype(np.int8),
                        time=time.to_numpy(), eof_scores=e["scores"][:, :m],
                        eof_components=e["components"][:m].astype(np.float32),
                        explained_variance_ratio=e["evr"][:m],
                        train_hours=tr, state_channels=np.array(STATE_CH),
                        rep_counties=reps)
    figures(cat, r, T)


def figures(cat, r, T):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plots import CAT, CMAP_DIV, CMAP_SEQ, INK2, county_map, style
    style()
    c = cfg()
    K = c["n_regimes"]
    tr = train_hours()
    htr = r["hard"][tr]
    anom = state_anomalies()[tr]
    reps = spatial.representatives()
    lat, lon = spatial.coords()
    names = STATE_CH
    i_msl, i_tcwv, i_u, i_v = (names.index(x) for x in ("msl", "tcwv", "u10", "v10"))
    u, v = (data.raw()[ch][tr][:, reps] for ch in ("u10", "v10"))

    # 1. composites: column water vapour anomaly (colour), pressure anomaly (contours), mean wind
    ncol = min(K, 4)
    nrow = int(np.ceil(K / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 3.3 * nrow), squeeze=False)
    comp = np.stack([anom[htr == k].mean(0) for k in range(K)])     # [K, 7, 152]
    vmax = float(np.abs(comp[:, i_tcwv]).max())
    for k in range(K):
        ax = axes[k // ncol][k % ncol]
        cellpos = cell_position()
        im = county_map(ax, comp[k, i_tcwv][cellpos], cmap=CMAP_DIV.reversed(), vmin=-vmax, vmax=vmax)
        cs = ax.tricontour(lon[reps], lat[reps], comp[k, i_msl], levels=5, colors="#333333",
                           linewidths=0.7)
        ax.clabel(cs, fmt="%.1f", fontsize=6)
        step = slice(None, None, 6)
        ax.quiver(lon[reps][step], lat[reps][step], u[htr == k].mean(0)[step],
                  v[htr == k].mean(0)[step], color="#111111", scale=60, width=0.006)
        row = cat.iloc[k]
        ax.set_title(f"Regime {k} · {row['share']:.0%} of hours\n"
                     f"P(rain, 6 h) = {row['p_rain_6h']:.2f}", fontsize=9)
    for j in range(K, nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label("column water vapour anomaly (kg m⁻²) — blue = moist")
    fig.suptitle("Weather regimes, wettest to driest: water vapour (colour), sea-level pressure "
                 "anomaly in hPa (contours), mean 10 m wind (arrows)", fontsize=10, y=0.995)
    fig.savefig(FIGURES / "regime_composites.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # 2. rain probability and seasonal make-up
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12.5, 3.6))
    x = np.arange(K)
    a1.bar(x, cat["p_rain_6h"], color=CAT[0], width=0.6)
    base = float((cat["p_rain_6h"] * cat["share"]).sum())
    a1.axhline(base, color=INK2, lw=1)
    a1.text(K - 0.5, base, f" all hours {base:.2f}", va="bottom", ha="right", fontsize=8)
    a1.set_xlabel("regime"), a1.set_ylabel("P(> 1 mm in next 6 h)"), a1.set_xticks(x)
    a1.set_title("Chance of rain by regime")
    bottom = np.zeros(K)
    for s, col in zip(("DJF", "MAM", "JJA", "SON"), CAT[:4]):
        a2.bar(x, cat[f"share_{s}"], bottom=bottom, label=s, color=col, edgecolor="#fcfcfb", lw=1.2)
        bottom += cat[f"share_{s}"].to_numpy()
    a2.set_xlabel("regime"), a2.set_ylabel("share of the regime's hours"), a2.set_xticks(x)
    a2.set_title("When each regime occurs"), a2.legend(ncol=4, fontsize=7, loc="upper center",
                                                      bbox_to_anchor=(0.5, -0.22), frameon=False)
    im = a3.imshow(T, cmap=CMAP_SEQ, vmin=0, vmax=1)
    for i in range(K):
        for j in range(K):
            if T[i, j] >= 0.015:
                a3.text(j, i, f"{T[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if T[i, j] > 0.5 else "#222222")
    a3.set_xlabel("regime next hour"), a3.set_ylabel("regime now")
    a3.set_xticks(x), a3.set_yticks(x), a3.set_title("Hour-to-hour transitions"), a3.grid(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "regime_summary.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # 3. selection curve
    p = RESULTS / "regime_selection_val.csv"
    if p.exists():
        df = pd.read_csv(p)
        sel = read_json(RESULTS / "regime_selected.json")
        g = df[df["K"] > 0]
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))
        shades = {5: "#9ec5f4", 10: "#2a78d6", 20: "#0d366b"}
        for ax, col, base, ttl in (
                (axes[0], "brier_rain_regime", sel["val_brier_rainonly"],
                 "Own rain history + regime probabilities"),
                (axes[1], "brier_own_regime", sel["val_brier_own"],
                 "All own variables + regime probabilities")):
            for (mode, m), gg in g.groupby(["mode", "n_state"]):
                ax.plot(gg["K"], gg[col], marker="o", ms=4, lw=1.6, color=shades[m],
                        ls="-" if mode == "anom" else (0, (4, 2)),
                        label=f"{'anomalies' if mode == 'anom' else 'raw'}, {m} EOFs")
            ax.axhline(base, color=INK2, lw=1)
            ax.text(g["K"].max(), base, "without regimes ", ha="right", va="bottom", fontsize=8,
                    color=INK2)
            ax.set_xlabel("number of regimes K"), ax.set_title(ttl)
        axes[0].plot([c["n_regimes"]], [sel["val_brier_rain_regime"]], marker="o", ms=12,
                     mfc="none", mec=INK2, mew=1.6, ls="none")
        axes[0].annotate("selected", (c["n_regimes"], sel["val_brier_rain_regime"]),
                         xytext=(8, 10), textcoords="offset points", fontsize=8, color=INK2)
        axes[0].set_ylabel("validation Brier, 6 h (lower is better)")
        axes[0].legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(FIGURES / "regime_selection.png", dpi=170, bbox_inches="tight")
        plt.close(fig)
    log("figures written")


if __name__ == "__main__":
    if "--catalogue" not in sys.argv:
        selection()
    catalogue()
