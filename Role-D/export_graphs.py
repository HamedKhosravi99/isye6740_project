"""For the slides: what one county listens to under each graph, at one real hour.

    python Role-D/export_graphs.py [--county Bibb] [--time "2022-01-16 06:00"]

Writes results/graph_example.json: every county's grid cell, and the focal county's row of
A for gcn (distance), gcn-wind (the upwind kernel at that hour) and gat (the trained seed-0
6-h model's attention, mean over heads, first and second layer), plus the wind at the county.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from src.data import load            # noqa: E402
from model import GraphLSTM          # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--county", default="Bibb")
    p.add_argument("--time", default="2022-01-16 06:00")
    a = p.parse_args()
    st = pd.read_parquet(ROOT / "data" / "spatial" / "static.parquet")
    c = int(np.flatnonzero(st.name.values == a.county)[0])
    d = load("test", 6)
    i = int(np.flatnonzero(pd.to_datetime(d["origin_time"]) == pd.Timestamp(a.time))[0])
    A = d["adjacency_distance"] + np.eye(159, dtype=np.float32)
    deg = A.sum(-1)
    gcn = A / np.sqrt(deg)[:, None] / np.sqrt(deg)[None, :]
    wind = d["wind_adjacency"](np.array([i]))[0]
    net = GraphLSTM("gat", float(d["threshold_mm"]))
    ck = torch.load(HERE / "runs" / "gat_H6_s0" / "best.pt", map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model"]); net.eval()
    T = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)  # noqa: E731
    mask = torch.as_tensor(d["distance_km"] <= 100)
    with torch.no_grad():
        out = net(T(d["x_seq"][[i]]), T(d["x_time"][[i]]), T(d["x_static"]), None, mask)
    att = [b.last_attention[0, c].mean(-1).numpy() for b in net.blocks]    # [n] per layer
    from src.spatial import winds
    uu, vv = winds()
    u = (uu[d["origin_idx"][i], c], vv[d["origin_idx"][i], c])
    res = {"county": a.county, "index": c, "time": a.time,
           "rows": st.row.tolist(), "cols": st.col.tolist(), "names": st.name.tolist(),
           "gcn": gcn[c].tolist(), "gcn_wind": wind[c].tolist(),
           "gat1": att[0].tolist(), "gat2": att[1].tolist(),
           "wind_u10_v10_ms": [float(u[0]), float(u[1])],
           "p_occ": float(out["p_occ"][0, c]), "y_total": float(d["y_total"][i, c])}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "graph_example.json").write_text(json.dumps(res))
    for k in ("gcn", "gcn_wind", "gat1", "gat2"):
        v = np.array(res[k]); top = np.argsort(-v)[:6]
        print(k, [(st.name[j], round(float(v[j]), 3)) for j in top])


if __name__ == "__main__":
    main()
