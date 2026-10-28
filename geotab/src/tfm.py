"""Tabular foundation models + context-selection strategies (retrieval baselines and SACR)."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import time
import warnings

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)

from common import SEED

warnings.filterwarnings("ignore")


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ------------------------------------------------------------- models -------
def tabpfn_predict(Xc, yc, Xq, device=None, n_estimators=2, seed=SEED):
    from tabpfn import TabPFNClassifier
    m = TabPFNClassifier(device=device or pick_device(),
                         ignore_pretraining_limits=True,
                         n_estimators=n_estimators, random_state=seed)
    m.fit(Xc, yc)
    return m.predict_proba(Xq)[:, 1]


def tabicl_predict(Xc, yc, Xq, device=None, n_estimators=2, seed=SEED):
    from tabicl import TabICLClassifier
    m = TabICLClassifier(device=device or pick_device(), n_estimators=n_estimators,
                         random_state=seed, verbose=False)
    m.fit(Xc, yc)
    return m.predict_proba(Xq)[:, 1]


# Measured on this host (Apple M4, 17 GB, B=2000, 1200 queries, 30 features):
#   TabPFN  cpu 127.3s | mps  26.4s      -> MPS
#   TabICL  cpu  15.2s | mps  82.9s      -> CPU
PREFERRED_DEVICE = {"TabPFN": "mps", "TabICL": "cpu", "TabDPT": "cpu",
                    "CtxLogReg": "cpu"}

def tabdpt_predict(Xc, yc, Xq, device=None, n_estimators=1, seed=SEED,
                   context_size=None, **kw):
    """TabDPT - a retrieval-based tabular foundation model.

    It performs its own per-query kNN retrieval over whatever pool it is fitted
    on, which makes it the established retrieval baseline of plan section 4.23.
    """
    from tabdpt import TabDPTClassifier
    m = TabDPTClassifier(device=device or "cpu")
    m.fit(np.ascontiguousarray(Xc, dtype=np.float32),
          np.ascontiguousarray(yc, dtype=np.int64))
    cs = context_size or int(min(len(yc), 2048))
    return m.predict_proba(np.ascontiguousarray(Xq, dtype=np.float32),
                           context_size=cs, seed=seed)[:, 1]


def ctxlogreg_predict(Xc, yc, Xq, device=None, n_estimators=1, seed=SEED, **kw):
    """Logistic regression fitted on exactly the selected context.

    A control that isolates how much of a context-selection effect is due to the
    foundation model and how much is due to the context itself: any retrieval
    method that helps TabPFN but not this control is exploiting in-context
    learning rather than a better-conditioned sample.  Also cheap enough to use
    as the smoke test for the context machinery.
    """
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(max_iter=1000, C=1.0)
    m.fit(Xc, yc)
    return m.predict_proba(Xq)[:, 1]


TFMS = {"TabPFN": tabpfn_predict, "TabICL": tabicl_predict,
        "TabDPT": tabdpt_predict, "CtxLogReg": ctxlogreg_predict}


def predict(model, Xc, yc, Xq, **kw):
    dev = kw.pop("device", None) or PREFERRED_DEVICE.get(model)
    if dev == "mps" and not torch.backends.mps.is_available():
        dev = "cpu"
    return TFMS[model](Xc, yc, Xq, device=dev, **kw)


# --------------------------------------------------- context selection ------
def _stratified_take(y, n, rng, idx=None):
    """Sample n indices preserving the class balance of y (both classes guaranteed)."""
    idx = np.arange(len(y)) if idx is None else np.asarray(idx)
    yy = y[idx]
    n = min(n, len(idx))
    pos, neg = idx[yy == 1], idx[yy == 0]
    if len(pos) == 0 or len(neg) == 0:
        return rng.choice(idx, size=n, replace=False)
    n_pos = int(round(n * len(pos) / len(idx)))
    n_pos = int(np.clip(n_pos, 1, min(len(pos), n - 1)))
    n_neg = n - n_pos
    if n_neg > len(neg):
        n_neg = len(neg)
        n_pos = min(len(pos), n - n_neg)
    return np.concatenate([rng.choice(pos, n_pos, replace=False),
                           rng.choice(neg, n_neg, replace=False)])


def ctx_random_global(src, budget, rng, **kw):
    return _stratified_take(src["y"], budget, rng)


def ctx_random_similar_domain(src, budget, rng, country_rank=None, R=5, **kw):
    """Random rows drawn from the R source countries closest to the target."""
    keep = np.isin(src["country"], country_rank[:R])
    idx = np.where(keep)[0]
    if len(idx) < budget:
        idx = np.arange(len(src["y"]))
    return _stratified_take(src["y"], budget, rng, idx)


# --------------------------------------------------------------------------
# Instance-level retrieval.
#
# An earlier version scored source rows by distance to the *centroid* of the
# target batch and then took the nearest n_pos positives and n_neg negatives.
# That is degenerate: the two classes sit at different distances from the
# centroid, so per-class top-k selection manufactures an association between
# "distance to centroid" and the label that is inverted relative to the real one.
# On a smoke test it drove AUROC to 0.14, far below chance.
#
# The retrieval below is anchor-based instead: sample anchors from the target
# batch, take each anchor's nearest source rows, and union them.  The resulting
# context covers the target's *distribution* rather than its mean, and the label
# mix inside each retrieved neighbourhood is left untouched.
# --------------------------------------------------------------------------
N_ANCHORS = 256
POOL_CAP = 80_000


def _subpool(n, budget, rng, pool=None):
    """Cap the candidate pool so the anchor-to-pool distance matrix stays cheap."""
    pool = np.arange(n) if pool is None else np.asarray(pool)
    cap = max(POOL_CAP, budget * 20)
    if len(pool) > cap:
        pool = rng.choice(pool, cap, replace=False)
    return pool


def _anchor_retrieve(Zs, Zt, budget, rng, n_anchors=N_ANCHORS):
    """Union of each anchor's nearest neighbours, in the given joint space.

    Returns local indices into `Zs`, ordered by how close they were retrieved.
    """
    n_t = len(Zt)
    if n_t == 0 or len(Zs) == 0:
        return np.arange(min(budget, len(Zs)))
    a_idx = (rng.choice(n_t, min(n_anchors, n_t), replace=False)
             if n_t > n_anchors else np.arange(n_t))
    A = np.ascontiguousarray(Zt[a_idx], dtype=np.float32)
    S = np.ascontiguousarray(Zs, dtype=np.float32)
    # squared euclidean distances, anchors x pool
    D = (S ** 2).sum(1)[None, :] - 2.0 * (A @ S.T) + (A ** 2).sum(1)[:, None]
    per = int(np.ceil(budget / len(A)))
    k = int(min(len(S), max(per * 3, per + 5)))     # over-retrieve, dedupe later
    nn = np.argpartition(D, kth=k - 1, axis=1)[:, :k]
    # order each anchor's own neighbours by distance so the union is rank-aware
    rows = np.arange(len(A))[:, None]
    order = np.argsort(D[rows, nn], axis=1)
    nn = nn[rows, order]
    # interleave by rank: every anchor contributes its 1st neighbour, then its 2nd...
    flat = nn.T.reshape(-1)
    _, first = np.unique(flat, return_index=True)
    sel = flat[np.sort(first)]
    return sel[:budget] if len(sel) >= budget else sel


def _mmr(Z, cand, budget, sim_to_target, eta=0.5, rng=None):
    """Maximal marginal relevance with an incrementally maintained redundancy term.

    A naive implementation recomputes the candidate-to-selected distance matrix on
    every step, which is O(k * n * |selected| * d).  Keeping a running
    nearest-selected similarity vector makes it O(k * n * d).
    """
    pool = np.asarray(cand)
    if len(pool) == 0:
        return np.array([], dtype=int)
    Zp = np.ascontiguousarray(Z[pool], dtype=np.float32)
    scores = np.asarray(sim_to_target, dtype=np.float64)[pool].copy()
    # Relevance and redundancy must live on the same scale or eta is meaningless:
    # a rank-based relevance spans thousands while euclidean distances span units,
    # which silently turns MMR back into plain top-k.
    fin = np.isfinite(scores)
    if fin.any():
        lo, hi = scores[fin].min(), scores[fin].max()
        scores = (scores - lo) / (hi - lo) if hi > lo else np.zeros_like(scores)
        scores[~fin] = -np.inf
    n = len(pool)
    k = int(min(budget, n))
    sel = np.empty(k, dtype=np.int64)
    nearest = np.full(n, -np.inf)
    sq = (Zp ** 2).sum(1)
    # distance scale for normalising the redundancy term
    smp = rng.choice(n, min(n, 512), replace=False) if rng is not None else np.arange(min(n, 512))
    dd = np.sqrt(np.maximum(sq[smp][:, None] + sq[smp][None, :]
                            - 2.0 * (Zp[smp] @ Zp[smp].T), 0.0))
    dscale = float(np.median(dd[dd > 0])) if (dd > 0).any() else 1.0
    dscale = dscale if dscale > 1e-9 else 1.0
    for t in range(k):
        obj = scores if t == 0 else scores - eta * nearest
        j = int(np.argmax(obj))
        sel[t] = pool[j]
        d2 = sq + sq[j] - 2.0 * (Zp @ Zp[j])
        np.maximum(nearest, -np.sqrt(np.maximum(d2, 0.0)) / dscale, out=nearest)
        scores[j] = -np.inf
        nearest[j] = np.inf
    return sel


def _joint(Zobs, M, lam, use_feature=True, use_missing=True):
    blocks = []
    if use_feature:
        blocks.append(np.nan_to_num(Zobs) * lam)
    if use_missing:
        blocks.append(np.asarray(M, dtype=np.float32) * (1.0 - lam))
    return np.hstack(blocks) if blocks else None


def _ensure_both_classes(sel, y, pool, order_fallback):
    """A context with one class cannot be fitted; top up from the ranked list."""
    ys = y[sel]
    for cls in (0, 1):
        if (ys == cls).sum() == 0:
            extra = pool[order_fallback][y[pool[order_fallback]] == cls][:20]
            if len(extra):
                sel = np.concatenate([sel[: max(1, len(sel) - len(extra))], extra])
                ys = y[sel]
    return sel


def _class_balance(sel, y, pool_ranked, budget, prevalence):
    """Nudge the context toward a target prevalence without re-sorting by distance.

    Excess-class members are dropped from the *back* of the retrieval order (the
    least similar), and the deficit is filled from the next-nearest rows of the
    minority class, so the similarity ordering is respected.
    """
    ys = y[sel]
    n_pos_want = int(np.clip(round(budget * prevalence), 1, budget - 1))
    pos = sel[ys == 1]
    neg = sel[ys == 0]
    if len(pos) > n_pos_want:
        pos = pos[:n_pos_want]
    elif len(pos) < n_pos_want:
        extra = pool_ranked[(y[pool_ranked] == 1) & ~np.isin(pool_ranked, sel)]
        pos = np.concatenate([pos, extra[: n_pos_want - len(pos)]])
    n_neg_want = budget - len(pos)
    if len(neg) > n_neg_want:
        neg = neg[:n_neg_want]
    elif len(neg) < n_neg_want:
        extra = pool_ranked[(y[pool_ranked] == 0) & ~np.isin(pool_ranked, sel)]
        neg = np.concatenate([neg, extra[: n_neg_want - len(neg)]])
    return np.concatenate([pos, neg])


def _retrieval_context(src, budget, rng, tgt, lam, use_feature, use_missing,
                       pool=None, diversity=False, class_balance=False):
    pool = _subpool(len(src["y"]), budget, rng, pool)
    Zs = _joint(src["Zobs"][pool], src["M"][pool], lam, use_feature, use_missing)
    Zt = _joint(tgt["Zobs"], tgt["M"], lam, use_feature, use_missing)
    if Zs is None or Zt is None:
        return _stratified_take(src["y"], budget, rng, pool)
    local = _anchor_retrieve(Zs, Zt, budget if not diversity else budget * 2, rng)
    if diversity and len(local) > budget:
        # Relevance for MMR is the *anchor-retrieval rank*, not distance to the
        # target centroid: scoring by centroid distance here would undo the
        # coverage property that anchor retrieval exists to provide.
        sim = np.full(len(Zs), -np.inf)
        sim[local] = -np.arange(len(local), dtype=float)
        local = _mmr(Zs, local, budget, sim, eta=0.3, rng=rng)
    sel = pool[local[:budget]]
    ranked = pool[_anchor_retrieve(Zs, Zt, min(len(pool), budget * 6), rng)]
    if class_balance:
        sel = _class_balance(sel, src["y"], ranked, budget, src["y"][pool].mean())
    sel = _ensure_both_classes(sel, src["y"], pool,
                               np.argsort(np.linalg.norm(Zs - Zt.mean(0), axis=1)))
    return sel[:budget]


def ctx_feature_nn(src, budget, rng, tgt=None, **kw):
    return _retrieval_context(src, budget, rng, tgt, 1.0, True, False)


def ctx_missing_nn(src, budget, rng, tgt=None, **kw):
    return _retrieval_context(src, budget, rng, tgt, 0.0, False, True)


def ctx_feature_missing_nn(src, budget, rng, tgt=None, lam=0.5, **kw):
    return _retrieval_context(src, budget, rng, tgt, lam, True, True)


def ctx_sacr(src, budget, rng, tgt=None, country_rank=None, R=5, lam=0.6,
             diversity=True, class_balance=True, use_domain=True,
             use_missing=True, use_feature=True, **kw):
    """SACR: domain retrieval -> anchor-based instance retrieval -> diversity ->
    class-balance control."""
    if use_domain and country_rank is not None:
        keep = np.isin(src["country"], country_rank[:R])
        pool = np.where(keep)[0]
        if len(pool) < budget * 2:
            pool = np.arange(len(src["y"]))
    else:
        pool = np.arange(len(src["y"]))
    if not (use_feature or use_missing):
        return _stratified_take(src["y"], budget, rng, pool)
    return _retrieval_context(src, budget, rng, tgt, lam, use_feature, use_missing,
                              pool=pool, diversity=diversity,
                              class_balance=class_balance)


CONTEXT_METHODS = {
    "RandomGlobal": ctx_random_global,
    "RandomSimilarDomain": ctx_random_similar_domain,
    "FeatureNN": ctx_feature_nn,
    "MissingnessNN": ctx_missing_nn,
    "FeatureMissingNN": ctx_feature_missing_nn,
    "SACR": ctx_sacr,
}
