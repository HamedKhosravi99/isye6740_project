"""Shared scorer — Phase 3, Drop 1.

    from src.score import save_predictions, score, compare, holm
    path = save_predictions(d, p_occ=P, mu_total=M, family="lgbm", variant="nearest", seed=0)
    print(score(path))                     # per county, then averaged; block-bootstrap 95 % CIs
    print(compare([a0, a1, a2], [b0, b1, b2]))   # paired a − b, seeds averaged per replicate

Prediction files: results/preds/<family>_<variant>__H<h>__<split>[__s<seed>].parquet,
one row per (origin, county), columns origin_time, county_id, p_occ, mu_total, y_total,
y_occ. family and variant use letters, digits and hyphens only (gcn-iso, not gcn_iso).
p_occ is P(total > H/6 mm); mu_total is the expected total in mm. A model that predicts only
one of them leaves the other column all-NaN.

Every file is validated before it is scored: no duplicate rows, every row of the split present
(the same rows for every model), and y_total / y_occ equal to the loader's truth — which
catches predictions shifted by an hour.

Uncertainty: blocks are 7-day periods counted from 1 January; each bootstrap replicate
resamples blocks with replacement, jointly for all counties (neighbouring counties are not
independent). The draws are fixed, so every file on the same rows gets the same replicates
and compare() is paired. Point estimates are the full-sample statistics.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src import data, spatial

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "results" / "preds"
COLUMNS = ["origin_time", "county_id", "p_occ", "mu_total", "y_total", "y_occ"]
SPLITS = ("val", "test", "test_common", "spatial", "cold24", "cold72", "cold168")
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}
N_BOOT = 1000
SEED = 6740
ECE_BINS = 10
TOP_Q = 0.99
NAME = re.compile(r"^(?P<family>[A-Za-z0-9-]+)_(?P<variant>[A-Za-z0-9-]+)__H(?P<horizon>\d+)"
                  r"__(?P<split>[a-z0-9_]+?)(?:__s(?P<seed>\d+))?\.parquet$")

# metric: (higher is better, what to use it for)
METRICS = {
    "rmse": (False, "headline"),
    "rmse_ex_top1": (False, "descriptive: drops rows by their observed value, so it rewards "
                            "shrunken forecasts; never a contrast or tuning target"),
    "mae": (False, "descriptive: not a proper score for a mean forecast"),
    "bias": (None, "diagnostic"),
    "auroc": (True, "headline"),
    "auprc": (True, "headline"),
    "brier": (False, "headline"),
    "ece": (False, "diagnostic: pooled over all rows (per-county ECE has a noise floor)"),
}
AMOUNT = ("rmse", "rmse_ex_top1", "mae", "bias")


# ------------------------------------------------------------------ files

def pred_path(family: str, variant: str, horizon: int, split: str, seed: int | None = None) -> Path:
    for part, value in (("family", family), ("variant", variant)):
        if not re.fullmatch(r"[A-Za-z0-9-]+", value):
            raise ValueError(f"{part} {value!r}: letters, digits and hyphens only")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    tail = "" if seed is None else f"__s{int(seed)}"
    return PRED_DIR / f"{family}_{variant}__H{horizon}__{split}{tail}.parquet"


def parse_name(path) -> dict:
    m = NAME.match(Path(path).name)
    if not m or m["split"] not in SPLITS:
        raise ValueError(f"{Path(path).name}: expected "
                         "<family>_<variant>__H<h>__<split>[__s<seed>].parquet")
    out = m.groupdict()
    out["horizon"] = int(out["horizon"])
    out["seed"] = None if out["seed"] is None else int(out["seed"])
    return out


def to_frame(d: dict, p_occ=None, mu_total=None) -> pd.DataFrame:
    """Prediction frame from a load() dict ([n, 159] arrays) or a tabular() dict (flat)."""
    if "keys" in d:
        keys, y, occ = d["keys"], d["y_total"], d["y_occ"]
        times, ids = keys["origin_time"].to_numpy(), keys["county_id"].to_numpy()
    else:
        n, m = d["y_total"].shape
        times = np.repeat(d["origin_time"].to_numpy(), m)
        ids = np.tile(d["county_id"], n)
        y, occ = d["y_total"].ravel(), d["y_occ"].ravel()
    nan = np.full(len(y), np.nan, np.float32)
    return pd.DataFrame({
        "origin_time": times, "county_id": ids.astype(str),
        "p_occ": nan if p_occ is None else np.asarray(p_occ, np.float32).ravel(),
        "mu_total": nan if mu_total is None else np.asarray(mu_total, np.float32).ravel(),
        "y_total": np.asarray(y, np.float32), "y_occ": np.asarray(occ, bool)})


def save_predictions(d: dict, p_occ=None, mu_total=None, *, family: str, variant: str,
                     split: str | None = None, seed: int | None = None,
                     allow_partial: bool = False) -> Path:
    """Validate and write a prediction file; returns its path. d is a load() or tabular()
    dict. split defaults to d["split"]; pass split="spatial" or "cold24" etc. when you
    assemble those files yourself (then d holds the assembled rows)."""
    split = split or d["split"]
    frame = to_frame(d, p_occ, mu_total)
    validate(frame, d["horizon"], split, allow_partial=allow_partial)
    path = pred_path(family, variant, d["horizon"], split, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False, compression="zstd")
    return path


# ------------------------------------------------------------------ truth and validation

@lru_cache(maxsize=16)
def truth(split: str, horizon: int) -> pd.DataFrame:
    """The canonical rows of a split: every (origin, county) a file must contain."""
    o = data.origins(split)
    _, total, occ = data.targets(o, horizon)
    ids = data.raw()["county_id"]
    return pd.DataFrame({"origin_time": np.repeat(data.raw()["time"][o].to_numpy(), len(ids)),
                         "county_id": np.tile(ids, len(o)),
                         "y_true": total.ravel(), "occ_true": occ.ravel()})


def validate(frame: pd.DataFrame, horizon: int, split: str,
             allow_partial: bool = False) -> pd.DataFrame:
    """Check a prediction frame; returns it merged with the truth, sorted by county, origin."""
    missing = [c for c in COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"missing columns {missing} (columns are {COLUMNS})")
    f = frame[COLUMNS].copy()
    f["origin_time"] = pd.to_datetime(f["origin_time"]).astype("datetime64[ns]")
    f["county_id"] = f["county_id"].astype(str)
    if f.duplicated(["origin_time", "county_id"]).any():
        raise ValueError("duplicate (origin_time, county_id) rows")
    for col in ("p_occ", "mu_total"):
        v = f[col].to_numpy(float)
        if np.isnan(v).any() and not np.isnan(v).all():
            raise ValueError(f"{col} has NaNs — leave it entirely NaN if you don't predict it")
        if np.isinf(v).any():
            raise ValueError(f"{col} has infinite values")
    p = f["p_occ"].to_numpy(float)
    if not np.isnan(p).all() and ((p < 0) | (p > 1)).any():
        raise ValueError("p_occ must be in [0, 1]")

    t = truth(split, horizon)
    m = f.merge(t, on=["origin_time", "county_id"], how="left", indicator=True)
    if (m["_merge"] != "both").any():
        bad = m.loc[m["_merge"] != "both", ["origin_time", "county_id"]].head(3)
        raise ValueError(f"{(m['_merge'] != 'both').sum()} rows are not in split {split!r}, "
                         f"e.g.\n{bad}")
    if len(m) < len(t) and not allow_partial:
        raise ValueError(f"{len(t) - len(m)} of the split's {len(t)} rows are missing — every "
                         f"model reports on the same rows (allow_partial=True for a quick check)")
    off = np.abs(m["y_total"].to_numpy(float) - m["y_true"].to_numpy(float)) > 1e-3
    if off.any() or (m["y_occ"].astype(bool) != m["occ_true"]).any():
        raise ValueError(f"y_total / y_occ disagree with the loader's truth on {off.sum()} rows"
                         f" — rows are probably misaligned{_shift_hint(m, horizon)}")
    m = m.drop(columns="_merge")
    order = {c: i for i, c in enumerate(data.raw()["county_id"])}
    m["county"] = m["county_id"].map(order)
    return m.sort_values(["county", "origin_time"]).reset_index(drop=True)


def _shift_hint(m: pd.DataFrame, horizon: int) -> str:
    """If the file's y matches the truth at another origin, say by how much it is shifted."""
    time = data.raw()["time"]
    head = m.head(2000)
    pos = time.get_indexer(head["origin_time"])
    cty = head["county_id"].map({c: i for i, c in enumerate(data.raw()["county_id"])}).to_numpy()
    y = head["y_total"].to_numpy(float)
    for s in range(-24, 25):
        q = pos + s
        if s == 0 or q.min() < 0 or q.max() + horizon >= len(time):
            continue
        _, tot, _ = data.targets(q, horizon)
        if np.allclose(tot[np.arange(len(q)), cty], y, atol=1e-3):
            return f" (they match the truth {abs(s)} h {'later' if s > 0 else 'earlier'})"
    return ""


# ------------------------------------------------------------------ weighted metrics

def _blocks(times: pd.Series) -> np.ndarray:
    """Block id of each row: its 7-day period counted from 1 January of its year."""
    t = pd.DatetimeIndex(times)
    week = (t.day_of_year.to_numpy() - 1) // 7
    return pd.factorize(pd.Series(t.year.to_numpy() * 100 + week))[0]


def _replicate_weights(n_blocks: int, n_boot: int) -> np.ndarray:
    """[1 + n_boot, n_blocks]: row 0 is the full sample (all ones)."""
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=n_boot)
    return np.vstack([np.ones((1, n_blocks)), counts]).astype(np.float64)


def _auroc(W, s, y):
    order = np.argsort(s, kind="mergesort")
    s, y, W = s[order], y[order], W[:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    group = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(s)]))
    neg, pos = W * ~y, W * y
    g = np.add.reduceat(neg, starts, axis=1)                    # negative weight per tie group
    below = np.cumsum(g, axis=1) - g                            # strictly lower scores
    num = (pos * (below + 0.5 * g)[:, group]).sum(1)
    den = pos.sum(1) * neg.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def _average_precision(W, s, y):
    order = np.argsort(-s, kind="mergesort")
    s, y, W = s[order], y[order], W[:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    tp = np.add.reduceat(W * y, starts, axis=1)
    fp = np.add.reduceat(W * ~y, starts, axis=1)
    ctp, cfp = np.cumsum(tp, axis=1), np.cumsum(fp, axis=1)
    prec = ctp / np.maximum(ctp + cfp, 1e-300)
    total = ctp[:, -1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, (tp * prec).sum(1) / total, np.nan)


def county_metrics(W, y, occ, p, mu, keep) -> tuple[dict, np.ndarray | None]:
    """Metrics for one county under replicate weights W [R, n]; keep = rows kept for
    rmse_ex_top1. Returns ({metric: [R]}, per-bin calibration gaps [R, bins] for the pooled
    ECE, or None)."""
    sw = W.sum(1)
    out, gap = {}, None
    if not np.isnan(mu).all():
        e = mu - y
        out["rmse"] = np.sqrt(W @ (e * e) / sw)
        out["rmse_ex_top1"] = np.sqrt(W[:, keep] @ (e[keep] ** 2) / W[:, keep].sum(1))
        out["mae"] = W @ np.abs(e) / sw
        out["bias"] = W @ e / sw
    if not np.isnan(p).all():
        out["auroc"] = _auroc(W, p, occ)
        out["auprc"] = _average_precision(W, p, occ)
        out["brier"] = W @ ((p - occ) ** 2) / sw
        bins = np.clip((p * ECE_BINS).astype(int), 0, ECE_BINS - 1)
        gap = W @ (np.eye(ECE_BINS)[bins] * (p - occ)[:, None])
    return out, gap


def _metrics(m: pd.DataFrame, q99: float, n_boot: int) -> tuple[dict, dict]:
    """{metric: [R, n_counties]} per county ("ece": [R], pooled), plus info."""
    blocks = _blocks(m["origin_time"])
    Wb = _replicate_weights(blocks.max() + 1, n_boot)
    res: dict[str, list] = {}
    gap_sum, weight_sum = 0.0, 0.0
    counties = []
    for c, g in m.groupby("county", sort=True):
        idx = g.index.to_numpy()
        W = Wb[:, blocks[idx]]
        y = g["y_true"].to_numpy(float)
        cm, gap = county_metrics(W, y, g["occ_true"].to_numpy(bool), g["p_occ"].to_numpy(float),
                                 g["mu_total"].to_numpy(float), y <= q99)
        for k, v in cm.items():
            res.setdefault(k, []).append(v)
        if gap is not None:
            gap_sum = gap_sum + gap
            weight_sum = weight_sum + W.sum(1)
        counties.append(c)
    per = {k: np.stack(v, axis=1) for k, v in res.items()}                   # [R, n_cty]
    if np.ndim(gap_sum):
        per["ece"] = np.abs(gap_sum).sum(1) / weight_sum                    # [R]
    info = {"n_rows": len(m), "n_counties": len(counties), "n_blocks": int(blocks.max() + 1),
            "n_boot": n_boot, "q99_mm": float(q99), "counties": np.array(counties)}
    return per, info


def _as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _evaluate(runs, horizon, split, n_boot, season, allow_partial=False):
    """Validate one or more runs (seeds) of one model on identical rows; metrics averaged
    over runs within each replicate. Returns (per, per_run_macro, info)."""
    frames, meta = [], None
    for r in _as_list(runs):
        if isinstance(r, (str, Path)):
            mm = parse_name(r)
            key = (mm["family"], mm["variant"], mm["horizon"], mm["split"])
            if meta is not None and key != meta:
                raise ValueError(f"runs of different models mixed: {key} vs {meta}")
            meta = key
            frames.append((pd.read_parquet(r), mm["horizon"], mm["split"], str(r)))
        else:
            if horizon is None or split is None:
                raise ValueError("pass horizon= and split= when scoring a DataFrame")
            frames.append((r, horizon, split, "<frame>"))
    horizon, split = frames[0][1], frames[0][2]
    if any((h, s) != (horizon, split) for _, h, s, _ in frames):
        raise ValueError("runs cover different horizons or splits")
    q99 = float(np.quantile(truth(split, horizon)["y_true"].to_numpy(float), TOP_Q))
    pers, keys = [], None
    for f, h, s, _ in frames:
        m = validate(f, h, s, allow_partial=allow_partial)
        if season is not None:
            m = m[m["origin_time"].dt.month.isin(SEASONS[season])].reset_index(drop=True)
        k = m[["origin_time", "county_id"]]
        if keys is not None and not k.equals(keys):
            raise ValueError("runs cover different rows")
        keys = k
        per, info = _metrics(m, q99, n_boot)
        pers.append(per)
    common = set.intersection(*(set(p) for p in pers))
    per = {k: np.mean([p[k] for p in pers], axis=0) for k in common}
    run_macro = {k: np.array([_macro(p[k])[0] for p in pers]) for k in common}
    info.update(split=split, horizon=horizon, season=season, n_runs=len(frames),
                files=[name for *_, name in frames],
                partial=len(keys) < len(truth(split, horizon)) and season is None)
    return per, run_macro, info, keys


def _macro(v):
    """County mean of a per-county metric [R, C] (pooled metrics are already [R])."""
    return v if v.ndim == 1 else np.nanmean(v, axis=1)


# ------------------------------------------------------------------ public API

@dataclass
class Score:
    summary: pd.DataFrame
    per_county: pd.DataFrame
    info: dict = field(default_factory=dict)

    def __repr__(self):
        i = self.info
        head = (f"{', '.join(Path(f).name for f in i['files'])}\n  split={i['split']} "
                f"H={i['horizon']} season={i['season'] or 'all'} runs={i['n_runs']} "
                f"rows={i['n_rows']} counties={i['n_counties']} blocks={i['n_blocks']} "
                f"B={i['n_boot']}" + ("  PARTIAL" if i.get("partial") else ""))
        cols = [c for c in self.summary.columns if c != "use"]
        return head + "\n" + self.summary[cols].to_string(float_format=lambda x: f"{x:.4f}")


def score(runs, horizon: int | None = None, split: str | None = None,
          n_boot: int = N_BOOT, season: str | None = None,
          allow_partial: bool = False) -> Score:
    """Per-county metrics, averaged over counties, with block-bootstrap 95 % CIs.

    runs: a prediction file (or DataFrame, with horizon= and split=), or a list of seeds of
    one model — metrics are then averaged over seeds and seed_sd reports their spread.
    season: "DJF", "MAM", "JJA" or "SON" scores only origins in those months, bootstrapping
    within them. See METRICS for which metrics are headline and which are descriptive.
    """
    per, run_macro, info, _ = _evaluate(runs, horizon, split, n_boot, season, allow_partial)
    names = spatial.counties()["name"].to_numpy()
    ids = data.raw()["county_id"]
    pc = pd.DataFrame({"county_id": ids[info["counties"]], "name": names[info["counties"]]})
    rows = []
    for k in [k for k in METRICS if k in per]:
        v = per[k]
        macro = _macro(v)
        lo, hi = np.nanpercentile(macro[1:], [2.5, 97.5])
        higher, use = METRICS[k]
        row = {"metric": k, "value": macro[0], "ci_low": lo, "ci_high": hi}
        if v.ndim == 2:
            point = v[0]
            pc[k] = point
            if higher is not None:
                j = np.nanargmax(point) if not higher else np.nanargmin(point)
                row.update(worst_county=pc["name"].iloc[j], worst_value=point[j])
        if info["n_runs"] > 1:
            row["seed_sd"] = run_macro[k].std(ddof=1)
        row["use"] = use
        rows.append(row)
    return Score(pd.DataFrame(rows).set_index("metric"), pc, info)


def compare(a, b, horizon: int | None = None, split: str | None = None,
            n_boot: int = N_BOOT, season: str | None = None,
            allow_partial: bool = False) -> pd.DataFrame:
    """Paired comparison a − b on identical rows. a and b: a file, a DataFrame, or a list of
    seed files of one model. Per metric: the difference of the county-averaged metric, its
    block-bootstrap 95 % CI, and a two-sided p-value from the normal approximation with the
    bootstrap standard error (continuous, so Holm can work with many contrasts).
    allow_partial: for validation subsets of expensive models (both sides on the same rows)."""
    pa, _, ia, ka = _evaluate(a, horizon, split, n_boot, season, allow_partial)
    pb, _, ib, kb = _evaluate(b, horizon, split, n_boot, season, allow_partial)
    if (ia["horizon"], ia["split"]) != (ib["horizon"], ib["split"]) or not ka.equals(kb):
        raise ValueError("a and b must cover the same split, horizon and rows")
    rows = []
    for k in [k for k in METRICS if k in pa and k in pb]:
        da, db = _macro(pa[k]), _macro(pb[k])
        diff = da - db
        se = float(np.std(diff[1:], ddof=1))
        lo, hi = np.percentile(diff[1:], [2.5, 97.5])
        p = (math.erfc(abs(diff[0]) / se / math.sqrt(2)) if se > 0
             else float(diff[0] == 0) if np.isfinite(diff[0]) else np.nan)
        higher, use = METRICS[k]
        better = None if higher is None or diff[0] == 0 else (
            "a" if (diff[0] > 0) == higher else "b")
        rows.append({"metric": k, "a": da[0], "b": db[0], "diff": diff[0], "se": se,
                     "ci_low": lo, "ci_high": hi, "p": p, "better": better,
                     "use": use})
    return pd.DataFrame(rows).set_index("metric")


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def score_all(pattern: str = "*.parquet", **kw) -> pd.DataFrame:
    """The cross-family table: one row per model × horizon × split in results/preds/, its
    seeds averaged."""
    groups: dict[tuple, list] = {}
    for path in sorted(PRED_DIR.glob(pattern)):
        m = parse_name(path)
        groups.setdefault((m["family"], m["variant"], m["horizon"], m["split"]), []).append(path)
    rows = []
    for (family, variant, horizon, split), paths in groups.items():
        s = score(paths, **kw)
        rows.append({"family": family, "variant": variant, "horizon": horizon, "split": split,
                     "n_seeds": len(paths), **s.summary["value"].to_dict()})
    return pd.DataFrame(rows)
