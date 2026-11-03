"""Reference baselines — and a worked example of the shared package from load to score.

    python src/baselines.py          # validation split only; writes results/preds/*__val.parquet

persistence   the total of the last H hours, repeated; p_occ = 1 if that total exceeded the
              threshold, else 0
climatology   per county, month and UTC hour: the mean total and the exceedance frequency over
              the train split

Person A's quick-baselines section extends these (24 h persistence, Lagrangian persistence)
and scores them on test_common with everyone else.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data                                     # noqa: E402
from src.score import compare, save_predictions, score   # noqa: E402


def persistence(d: dict) -> tuple[np.ndarray, np.ndarray]:
    """Previous-H total as the forecast; p_occ = 1 if it exceeded the threshold."""
    tp = data.raw()["tp"].astype(np.float64)
    c = np.concatenate([np.zeros((1, tp.shape[1])), np.cumsum(tp, 0)])
    o, h = d["origin_idx"], d["horizon"]
    prev = c[o + 1] - c[o + 1 - h]                        # rain over (t − H, t]
    return (prev > d["threshold_mm"]).astype(np.float32), prev.astype(np.float32)


def climatology(d: dict) -> tuple[np.ndarray, np.ndarray]:
    """Train-split mean total and exceedance frequency per county × month × UTC hour."""
    tr = data.load("train", d["horizon"])
    def key(times):
        return (times.month.to_numpy() - 1) * 24 + times.hour.to_numpy()
    k_tr, k = key(tr["origin_time"]), key(d["origin_time"])
    n_cell = 12 * 24
    cnt = np.bincount(k_tr, minlength=n_cell)[:, None]
    mean = np.zeros((n_cell, tr["y_total"].shape[1]))
    freq = np.zeros_like(mean)
    np.add.at(mean, k_tr, tr["y_total"])
    np.add.at(freq, k_tr, tr["y_occ"])
    mean, freq = mean / np.maximum(cnt, 1), freq / np.maximum(cnt, 1)
    return freq[k].astype(np.float32), mean[k].astype(np.float32)


def main():
    for h in data.HORIZONS:
        d = data.load("val", h)
        paths = {}
        for name, fn in (("persistence", persistence), ("climatology", climatology)):
            p_occ, mu = fn(d)
            paths[name] = save_predictions(d, p_occ, mu, family="baseline", variant=name)
        print(f"\n=== H = {h} h (val) " + "=" * 50)
        for name, path in paths.items():
            s = score(path)
            print(f"{name:12s} " + "  ".join(f"{k} {s.summary.loc[k, 'value']:.4f}"
                                             for k in ("rmse", "auroc", "auprc", "brier")))
        if h == 6:
            print("\nclimatology − persistence, paired block bootstrap:")
            print(compare(paths["climatology"], paths["persistence"]).drop(columns="use")
                  .to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
