"""Role A artefacts for other roles: learned regions and weather regimes.

    import sys; sys.path.insert(0, "Vivian_Role-A")
    from artefacts import learned_regions, regime_table

    r = learned_regions()            # same dict as src.spatial.regions(): division, names,
    r["membership"]                  # membership [159, 9], adjacency [9, 9], centroid [9, 2]
    learned_regions("JJA")           # the map learned from one season's rain (DJF, MAM, JJA, SON)

    g = regime_table()               # post [T, K] regime probabilities for every hour of the
    g["post"][d["origin_idx"]]       # data file — index it with a loader dict's origin_idx

Both are optional inputs (the plan's fallback is NOAA's divisions in data/spatial/). They were
fitted on the train split only: regions from 6-h rain anomalies, regimes from the
non-precipitation variables. The regime probabilities at hour t use only that hour's state.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src import spatial  # noqa: E402


def learned_regions(which: str = "all") -> dict:
    """Regions learned from rain, in the layout of src.spatial.regions().
    which: "all" (the year-round map, each region one connected piece) or a season."""
    name = "regions_learned.json" if which == "all" else f"regions_learned_{which}.json"
    spec = json.loads((HERE / name).read_text())
    ids = spatial.counties()["county_id"].tolist()
    division = np.array([spec["division_of"][c] - 1 for c in ids])
    n = len(spec["names"])
    lat, lon = spatial.coords()
    centroid = np.array([[lat[division == r].mean(), lon[division == r].mean()] for r in range(n)])
    return {"division": division, "names": list(spec["names"]),
            "membership": np.eye(n, dtype=np.float32)[division],
            "adjacency": np.array(spec["adjacency"], dtype=np.int8), "centroid": centroid,
            "note": spec["note"]}


def regime_table() -> dict:
    """Regime probabilities and the EOF scores they were built on, for every hour of the data
    file: post [T, K] (regimes numbered wettest to driest), hard [T], eof_scores [T, m],
    eof_components [m, 7 × 152], time [T]."""
    z = np.load(HERE / "regimes.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}
