"""Plot helpers for Role A: one look for every figure, and Georgia county maps.

County outlines come from the Census cartographic boundary file (5 m), downloaded once into
data/external/ (git-ignored). Without network access the maps fall back to the ERA5 grid
cells the data were sampled on.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from common import ROOT, spatial

COUNTY_ZIP = ROOT / "data" / "external" / "cb_2023_us_county_5m.zip"
COUNTY_URL = "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_county_5m.zip"

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# categorical slots, fixed order
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
NEUTRAL = "#b4b2a9"
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
REDS = ["#f9d5d0", "#f2aaa3", "#ea7f78", "#e34948", "#bb3634", "#8f2625", "#661817"]


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "lines.markersize": 6,
        "legend.frameon": False, "text.color": INK, "axes.titlecolor": INK,
    })


def _cmaps():
    from matplotlib.colors import LinearSegmentedColormap
    seq = LinearSegmentedColormap.from_list("seq_blue", ["#eef4fd"] + BLUES)
    div = LinearSegmentedColormap.from_list("div_blue_red", BLUES[::-1][1:] + ["#f0efec"] + REDS[:-1])
    return seq, div


CMAP_SEQ, CMAP_DIV = _cmaps()


@lru_cache(maxsize=None)
def county_shapes():
    """GeoDataFrame of the 159 counties in the data's county order, or None."""
    try:
        import geopandas as gpd
        if not COUNTY_ZIP.exists():
            import urllib.request
            COUNTY_ZIP.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(COUNTY_URL, COUNTY_ZIP)
        g = gpd.read_file(f"zip://{COUNTY_ZIP}")
        g = g[g["STATEFP"] == "13"].set_index("GEOID")
        return g.loc[spatial.counties()["county_id"].tolist()].reset_index()
    except Exception as e:                                   # no network / no geopandas
        print(f"[plots] county outlines unavailable ({type(e).__name__}); using grid cells")
        return None


def county_map(ax, values, cmap=None, vmin=None, vmax=None, colors=None, edge=SURFACE, lw=0.4):
    """Fill the counties by `values` [159] through a colormap, or with explicit `colors` [159].
    Returns a ScalarMappable for a colourbar (None with explicit colours)."""
    import matplotlib as mpl
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle
    g = county_shapes()
    sm = None
    if colors is None:
        norm = mpl.colors.Normalize(vmin if vmin is not None else np.nanmin(values),
                                    vmax if vmax is not None else np.nanmax(values))
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap or CMAP_SEQ)
        colors = [sm.to_rgba(v) if np.isfinite(v) else GRID for v in values]
    if g is not None:
        g.plot(ax=ax, color=list(colors), edgecolor=edge, linewidth=lw)
    else:
        lat, lon = spatial.coords()
        ax.add_collection(PatchCollection(
            [Rectangle((x - 0.125, y - 0.125), 0.25, 0.25) for x, y in zip(lon, lat)],
            facecolors=list(colors), edgecolors=edge, linewidths=lw))
        ax.set_xlim(lon.min() - 0.3, lon.max() + 0.3), ax.set_ylim(lat.min() - 0.3, lat.max() + 0.3)
    ax.set_aspect(1.0 / np.cos(np.radians(32.7)))
    ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    ax.set_axis_off()
    for s in ax.spines.values():
        s.set_visible(False)
    return sm


def region_outline(ax, labels, color=INK, lw=1.1):
    """Draw the boundaries of regions (labels [159]) on top of a county map."""
    g = county_shapes()
    if g is None:
        return
    gg = g.assign(_r=np.asarray(labels)).dissolve("_r")
    gg.boundary.plot(ax=ax, color=color, linewidth=lw)
    ax.set_axis_off()


def region_colors(labels, adjacency=None) -> list[str]:
    """One colour per region so that touching regions never share one: greedy colouring of
    the region adjacency graph over the eight categorical hues plus a neutral."""
    labels = np.asarray(labels)
    K = labels.max() + 1
    pal = CAT + [NEUTRAL]
    if adjacency is None:
        C = spatial.contiguity()
        adjacency = np.zeros((K, K), bool)
        i, j = np.nonzero(C)
        adjacency[labels[i], labels[j]] = True
    chosen = {}
    for r in np.argsort(-adjacency.sum(1)):                  # most-connected first
        used = {chosen[q] for q in np.flatnonzero(adjacency[r]) if q in chosen and q != r}
        free = [c for c in range(len(pal)) if c not in used and c not in chosen.values()] or \
               [c for c in range(len(pal)) if c not in used] or [r % len(pal)]
        chosen[r] = free[0]
    return [pal[chosen[r]] for r in labels]


def label_regions(ax, labels, names=None, fontsize=8):
    """Region number (or name) at each region's centroid — identity never by colour alone."""
    import matplotlib.patheffects as pe
    lat, lon = spatial.coords()
    labels = np.asarray(labels)
    for r in np.unique(labels):
        m = labels == r
        ax.text(lon[m].mean(), lat[m].mean(), str(r + 1) if names is None else names[r],
                ha="center", va="center", fontsize=fontsize, color=INK, fontweight="bold",
                path_effects=[pe.withStroke(linewidth=2.2, foreground=SURFACE)])


def end_labels(ax, xs, ys, texts, dx=0.02, fontsize=8, min_gap=None):
    """Direct labels at line ends, nudged apart vertically so they do not collide."""
    ys = np.asarray(ys, float)
    lo, hi = ax.get_ylim()
    gap = min_gap if min_gap is not None else 0.055 * (hi - lo)
    order = np.argsort(ys)
    placed = ys.copy()
    for a, b in zip(order[:-1], order[1:]):
        if placed[b] - placed[a] < gap:
            placed[b] = placed[a] + gap
    x0, x1 = ax.get_xlim()
    for x, y, t in zip(xs, placed, texts):
        ax.text(x + dx * (x1 - x0), y, t, ha="left", va="center", fontsize=fontsize, color=INK2,
                clip_on=False)
