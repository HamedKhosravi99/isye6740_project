"""Regions: where does Georgia's rain move together?

    python Vivian_Role-A/02_regions.py

Data: 6-h rain totals (log1p mm) on the 152 distinct grid cells, mean seasonal-diurnal cycle
removed, at the hours of the train split only. Twins share a cell and always share a region.

Methods, each asked for nine regions so they can be compared with NOAA's nine climate divisions:
  spectral     spectral clustering on the correlation graph (affinity = positive correlation)
  eof-kmeans   k-means on the EOF loadings of each cell (leading 8 EOFs, scaled by √variance)
  eof-gmm      Gaussian mixture (tied covariance) on the same loadings
  ward         Ward clustering of the loadings, constrained to merge only touching counties
  geo-kmeans   k-means on latitude/longitude — distance alone, no weather

Scores:
  ARI vs NOAA      adjusted Rand index against the nine NOAA divisions
  pieces           connected pieces over all regions (9 = every region is one piece)
  val R²           on the VALIDATION weeks: share of the between-county variance of rain that
                   the mean of a county's region (leaving that county out) explains
  stability        mean ARI between the map and maps re-learned from resampled training weeks

The regions offered to Persons D and E (artefacts/regions_learned.json, same layout as
data/spatial/regions_noaa.json) are the highest-val-R² map among those whose nine regions are
each one piece — a rule fixed here, using train and validation data only.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from common import ARTEFACTS, FIGURES, RESULTS, cell_position, data, harmonics, log, md_table, spatial, train_hours

warnings.filterwarnings("ignore")
K_NOAA, N_EOF, WIN, N_BOOT = 9, 8, 6, 30
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}
REPS = spatial.representatives()
CELLPOS = cell_position()                                   # county → cell position


# ------------------------------------------------------------------ data

def rain_anomalies(hours: np.ndarray) -> np.ndarray:
    """[n, 152] log1p of the rain over (t − 6, t], minus the train seasonal-diurnal mean."""
    r = data.raw()
    c = np.concatenate([np.zeros((1, len(REPS))), np.cumsum(r["tp"][:, REPS], 0, dtype=np.float64)])
    x = lambda h: np.log1p(np.maximum(c[h + 1] - c[h + 1 - WIN], 0.0))
    tr = train_hours()
    Hm = harmonics(r["time"])
    beta = np.linalg.lstsq(Hm[tr], x(tr), rcond=None)[0]
    return x(hours) - Hm[hours] @ beta


def cell_contiguity() -> np.ndarray:
    """[152, 152] bool: cells whose counties share a boundary."""
    M = np.eye(len(REPS))[CELLPOS]                                        # [159, 152]
    C = (M.T @ spatial.contiguity() @ M) > 0
    np.fill_diagonal(C, False)
    return C


def loadings(X: np.ndarray, q: int = N_EOF) -> tuple[np.ndarray, np.ndarray]:
    """EOF loadings of each cell [152, q] (correlation-matrix EOFs × √eigenvalue) and the
    explained variance ratio of every EOF."""
    w, V = np.linalg.eigh(np.corrcoef(X.T))
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order]
    V = V * np.sign(V[np.abs(V).argmax(0), np.arange(V.shape[1])])
    return V[:, :q] * np.sqrt(w[:q]), w / w.sum()


# ------------------------------------------------------------------ clustering

def canonical(labels: np.ndarray) -> np.ndarray:
    """Renumber regions from north to south (west first within 0.3° of latitude)."""
    lat, lon = spatial.coords()
    lat, lon = lat[REPS], lon[REPS]
    ids = np.unique(labels)
    cen = np.array([[lat[labels == r].mean(), lon[labels == r].mean()] for r in ids])
    order = np.lexsort((cen[:, 1], -np.round(cen[:, 0] / 0.3)))
    new = np.empty(len(ids), int)
    new[order] = np.arange(len(ids))
    return new[np.searchsorted(ids, labels)]


def cluster(method: str, X: np.ndarray, K: int, seed: int = 0) -> np.ndarray:
    if method == "spectral":
        A = np.clip(np.corrcoef(X.T), 0.0, None)
        lab = SpectralClustering(K, affinity="precomputed", n_init=20,
                                 random_state=seed).fit_predict(A)
    elif method == "eof-kmeans":
        lab = KMeans(K, n_init=20, random_state=seed).fit_predict(loadings(X)[0])
    elif method == "eof-gmm":
        lab = GaussianMixture(K, covariance_type="tied", n_init=10, reg_covar=1e-4,
                              random_state=seed).fit_predict(loadings(X)[0])
    elif method == "ward":
        lab = AgglomerativeClustering(K, linkage="ward",
                                      connectivity=cell_contiguity()).fit_predict(loadings(X)[0])
    elif method == "geo-kmeans":
        lat, lon = spatial.coords()
        xy = np.column_stack([lat[REPS], lon[REPS] * np.cos(np.radians(32.7))])
        lab = KMeans(K, n_init=20, random_state=seed).fit_predict(xy)
    else:
        raise ValueError(method)
    return canonical(lab)


METHODS = ("spectral", "eof-kmeans", "eof-gmm", "ward", "geo-kmeans")


def pieces(labels: np.ndarray) -> int:
    C = cell_contiguity()
    return int(sum(connected_components(C[np.ix_(labels == r, labels == r)], directed=False)[0]
                   for r in np.unique(labels)))


def loo_r2(X: np.ndarray, labels: np.ndarray) -> float:
    """Share of the between-cell variance explained by the leave-one-out mean of a cell's
    region. A one-cell region falls back to the leave-one-out state mean (explains nothing)."""
    n = X.shape[1]
    state = (X.sum(1, keepdims=True) - X) / (n - 1)
    pred = state.copy()
    for r in np.unique(labels):
        m = labels == r
        if m.sum() > 1:
            pred[:, m] = (X[:, m].sum(1, keepdims=True) - X[:, m]) / (m.sum() - 1)
    return float(1.0 - ((X - pred) ** 2).sum() / ((X - state) ** 2).sum())


def week_bootstrap(hours: np.ndarray, rng) -> np.ndarray:
    """Positions of `hours` resampled by whole weeks."""
    week = hours // 168
    ids = np.unique(week)
    draw = rng.choice(ids, len(ids), replace=True)
    pos = {w: np.flatnonzero(week == w) for w in ids}
    return np.concatenate([pos[w] for w in draw])


def match_to(ref: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Relabel `labels` so each region takes the number of the reference region it overlaps
    most (Hungarian assignment) — for consistent colours across maps."""
    K = max(ref.max(), labels.max()) + 1
    overlap = np.zeros((K, K))
    np.add.at(overlap, (labels, ref), 1)
    row, col = linear_sum_assignment(-overlap)
    mapping = dict(zip(row, col))
    return np.array([mapping[l] for l in labels])


# ------------------------------------------------------------------ main

def main():
    tr, va = train_hours(), data.split_origins()["val"]
    Xtr, Xva = rain_anomalies(tr), rain_anomalies(va)
    noaa159 = spatial.regions()["division"]
    noaa = noaa159[REPS]
    months = data.raw()["time"][tr].month.to_numpy()
    rng = np.random.default_rng(6740)

    # ---- 1. methods at K = 9
    maps = {"noaa": noaa}
    rows = [{"method": "noaa", "ari_vs_noaa": 1.0, "pieces": pieces(noaa),
             "val_r2": loo_r2(Xva, noaa), "train_r2": loo_r2(Xtr, noaa), "stability": np.nan,
             "smallest_region": int(np.bincount(noaa).min())}]
    boots = [week_bootstrap(tr, rng) for _ in range(N_BOOT)]
    for meth in METHODS:
        lab = cluster(meth, Xtr, K_NOAA)
        maps[meth] = lab
        stab = np.nan if meth == "geo-kmeans" else float(np.mean(
            [adjusted_rand_score(lab, cluster(meth, Xtr[b], K_NOAA)) for b in boots]))
        rows.append({"method": meth, "ari_vs_noaa": adjusted_rand_score(noaa, lab),
                     "pieces": pieces(lab), "val_r2": loo_r2(Xva, lab),
                     "train_r2": loo_r2(Xtr, lab), "stability": stab,
                     "smallest_region": int(np.bincount(lab).min())})
        log(f"{meth:11s} ARI vs NOAA {rows[-1]['ari_vs_noaa']:.3f}  pieces {rows[-1]['pieces']}  "
            f"val R² {rows[-1]['val_r2']:.3f}  stability {stab:.2f}")
    methods = pd.DataFrame(rows)
    methods.to_csv(RESULTS / "regions_methods.csv", index=False)
    names = list(maps)
    ari = pd.DataFrame([[adjusted_rand_score(maps[a], maps[b]) for b in names] for a in names],
                       index=names, columns=names)
    ari.to_csv(RESULTS / "regions_ari_between_methods.csv")

    # ---- 2. how many regions?
    krows = []
    for K in range(2, 16):
        for meth in ("spectral", "ward", "geo-kmeans"):
            lab = cluster(meth, Xtr, K)
            krows.append({"K": K, "method": meth, "val_r2": loo_r2(Xva, lab), "pieces": pieces(lab)})
    kdf = pd.DataFrame(krows)
    kdf.to_csv(RESULTS / "regions_by_k.csv", index=False)

    # ---- 3. seasons
    D = spatial.distance_km()[np.ix_(REPS, REPS)]
    iu = np.triu_indices(len(REPS), 1)
    band = (D[iu] >= 100) & (D[iu] < 150)
    srows, smaps = [], {}
    for s, mon in [("all", tuple(range(1, 13)))] + list(SEASONS.items()):
        X = Xtr[np.isin(months, mon)]
        C = np.corrcoef(X.T)
        evr = loadings(X)[1]
        # e-folding distance of the correlation: least squares of log r on distance, r > 0.05
        ok = (C[iu] > 0.05) & (D[iu] > 0)
        slope = np.polyfit(D[iu][ok], np.log(C[iu][ok]), 1)[0]
        lab = cluster("spectral", X, K_NOAA) if s != "all" else maps["spectral"]
        smaps[s] = lab
        srows.append({"season": s, "n_hours": len(X), "corr_100_150km": C[iu][band].mean(),
                      "efold_km": -1.0 / slope, "eof1_share": evr[0], "eof1to3_share": evr[:3].sum(),
                      "n_eofs_for_80pct": int(np.searchsorted(np.cumsum(evr), 0.8) + 1),
                      "ari_vs_noaa": adjusted_rand_score(noaa, lab), "pieces": pieces(lab),
                      "val_r2_all_year": loo_r2(Xva, lab)})
    seasons = pd.DataFrame(srows)
    seasons.to_csv(RESULTS / "regions_seasons.csv", index=False)
    sn = list(SEASONS)
    sari = pd.DataFrame([[adjusted_rand_score(smaps[a], smaps[b]) for b in sn] for a in sn],
                        index=sn, columns=sn)
    sari.to_csv(RESULTS / "regions_ari_between_seasons.csv")
    print(methods.round(3).to_string(), "\n", seasons.round(3).to_string(), "\n", sari.round(2))

    # ---- 4. the regions offered to D and E
    ok = methods[(methods["method"].isin(METHODS[:-1])) & (methods["pieces"] == K_NOAA)]
    chosen = ok.sort_values("val_r2", ascending=False)["method"].iloc[0]
    log(f"learned regions: {chosen}")
    save_regions(ARTEFACTS / "regions_learned.json", maps[chosen][CELLPOS], chosen,
                 f"Role A learned regions: {chosen} on the correlation of 6-h rain anomalies, "
                 "train split only. Chosen as the highest validation R² among maps whose nine "
                 "regions are each one connected piece.")
    for s in sn:
        save_regions(ARTEFACTS / f"regions_learned_{s}.json", smaps[s][CELLPOS], "spectral",
                     f"Role A seasonal regions ({s}): spectral clustering on the correlation of "
                     "6-h rain anomalies in that season, train split only. Regions need not be "
                     "connected.")
    figures(maps, methods, smaps, seasons, kdf, Xtr, chosen)
    (RESULTS / "regions_summary.md").write_text(
        "## Regions at K = 9\n\n" + md_table(methods, "{:.3f}") +
        "\n\n## Agreement between methods (adjusted Rand index)\n\n" +
        md_table(ari.round(2).reset_index().rename(columns={"index": ""}), "{:.2f}") +
        "\n\n## Seasons\n\n" + md_table(seasons, "{:.3f}") +
        "\n\n## Agreement between seasonal maps (adjusted Rand index)\n\n" +
        md_table(sari.round(2).reset_index().rename(columns={"index": ""}), "{:.2f}") +
        f"\n\nLearned regions offered to D and E: **{chosen}**.\n")


def save_regions(path, labels159: np.ndarray, method: str, note: str):
    """Write regions in the layout of data/spatial/regions_noaa.json."""
    ids = spatial.counties()["county_id"].tolist()
    K = int(labels159.max()) + 1
    C = spatial.contiguity()
    adj = np.zeros((K, K), int)
    i, j = np.nonzero(C)
    adj[labels159[i], labels159[j]] = 1
    np.fill_diagonal(adj, 0)
    lat, lon = spatial.coords()
    names = [f"R{r + 1} ({lat[labels159 == r].mean():.1f}N, {-lon[labels159 == r].mean():.1f}W)"
             for r in range(K)]
    path.write_text(json.dumps({
        "source": f"Vivian_Role-A/02_regions.py ({method})", "note": note, "names": names,
        "division_of": {c: int(l) + 1 for c, l in zip(ids, labels159)},
        "adjacency": adj.tolist()}, indent=1))


def figures(maps, methods, smaps, seasons, kdf, Xtr, chosen):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plots import (CAT, CMAP_DIV, INK2, NEUTRAL, county_map, end_labels, label_regions,
                       region_outline, style)
    style()
    pal = np.array(CAT + [NEUTRAL])
    noaa = maps["noaa"]
    titles = {"noaa": "NOAA climate divisions", "spectral": "Spectral clustering",
              "eof-kmeans": "k-means on EOF loadings", "eof-gmm": "Gaussian mixture on EOF loadings",
              "ward": "Ward, touching counties only", "geo-kmeans": "k-means on location only"}

    def draw(ax, lab, title):
        shown = match_to(noaa, lab)                       # colours follow the NOAA division
        county_map(ax, None, colors=pal[shown[CELLPOS]])
        region_outline(ax, shown[CELLPOS])
        label_regions(ax, shown[CELLPOS])
        ax.set_title(title, fontsize=9)

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 8.6))
    for ax, name in zip(axes.ravel(), titles):
        row = methods.set_index("method").loc[name]
        sub = (f"\nARI vs NOAA {row['ari_vs_noaa']:.2f} · val R² {row['val_r2']:.2f}"
               if name != "noaa" else f"\nval R² {row['val_r2']:.2f}")
        draw(ax, maps[name], titles[name] + sub)
    fig.suptitle("Nine regions of Georgia from 6-h rain (train split) — "
                 "numbers and colours matched one-to-one to the NOAA division each region overlaps most", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIGURES / "regions_methods.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.3))
    for ax, s in zip(axes, SEASONS):
        row = seasons.set_index("season").loc[s]
        draw(ax, smaps[s], f"{s}\ncorrelation at 100–150 km {row['corr_100_150km']:.2f} · "
                           f"EOF 1 {row['eof1_share']:.0%}")
    fig.suptitle("Spectral regions learned separately in each season", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIGURES / "regions_seasons.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    L, evr = loadings(Xtr, 4)
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.0))
    vmax = float(np.abs(L).max())
    for j, ax in enumerate(axes):
        sm = county_map(ax, L[:, j][CELLPOS], cmap=CMAP_DIV, vmin=-vmax, vmax=vmax)
        ax.set_title(f"EOF {j + 1} · {evr[j]:.0%} of variance", fontsize=9)
    cb = fig.colorbar(sm, ax=axes, shrink=0.75, pad=0.015)
    cb.set_label("loading (correlation with the EOF's time series)")
    fig.suptitle("Leading EOFs of 6-h rain anomalies: statewide mean, north–south, east–west",
                 fontsize=10, x=0.01, ha="left")
    fig.savefig(FIGURES / "regions_eofs.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    lab = {"spectral": "spectral (rain correlation)", "ward": "Ward (rain, touching counties)",
           "geo-kmeans": "location only"}
    ends = []
    for meth, col in zip(lab, CAT[:3]):
        g = kdf[kdf["method"] == meth]
        ax.plot(g["K"], g["val_r2"], color=col, marker="o", ms=4, label=lab[meth])
        ends.append(g["val_r2"].iloc[-1])
    r2n = methods.set_index("method").loc["noaa", "val_r2"]
    ax.plot([K_NOAA], [r2n], marker="D", ms=8, color=INK2, ls="none", label="NOAA divisions",
            mec="#fcfcfb", mew=1.5)
    ax.set_xlim(1.5, 15.5)
    ax.annotate("NOAA divisions", (K_NOAA, r2n), xytext=(K_NOAA + 0.3, r2n - 0.035), fontsize=8,
                color=INK2)
    ax.set_xlabel("number of regions"), ax.set_ylabel("validation R² of the region mean")
    ax.set_title("How much of the between-county rain pattern do regions explain?")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.savefig(FIGURES / "regions_by_k.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    log("figures written")


if __name__ == "__main__":
    main()
