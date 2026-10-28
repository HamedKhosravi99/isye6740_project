"""Minimal sklearn-style wrapper around rtdl_revisiting_models.FTTransformer."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch

# Torch CPU reductions must not spawn an OpenMP team: LightGBM / CatBoost have
# already created their own pools in this process and the two deadlock on the
# shared libomp join barrier.  All heavy work happens on MPS/CUDA anyway.
torch.set_num_threads(1)
import torch.nn.functional as F
from rtdl_revisiting_models import FTTransformer

from common import SEED


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class FTTransformerClassifier:
    """Continuous features are standardised upstream; categoricals arrive as codes."""

    def __init__(self, n_cont, cat_cardinalities, d_block=192, n_blocks=3,
                 attention_n_heads=8, dropout=0.1, lr=1e-4, weight_decay=1e-5,
                 epochs=12, batch_size=1024, patience=3, device=None, seed=SEED,
                 verbose=True):
        self.n_cont = n_cont
        self.cat_cardinalities = list(cat_cardinalities)
        self.kw = dict(d_block=d_block, n_blocks=n_blocks,
                       attention_n_heads=attention_n_heads,
                       attention_dropout=dropout, ffn_d_hidden=None,
                       ffn_d_hidden_multiplier=4 / 3, ffn_dropout=dropout,
                       residual_dropout=0.0)
        self.lr, self.wd = lr, weight_decay
        self.epochs, self.bs, self.patience = epochs, batch_size, patience
        self.device = device or pick_device()
        self.seed, self.verbose = seed, verbose

    def _build(self):
        torch.manual_seed(self.seed)
        self.model = FTTransformer(n_cont_features=self.n_cont,
                                   cat_cardinalities=self.cat_cardinalities,
                                   d_out=1, **self.kw).to(self.device)
        self.opt = self.model.make_default_optimizer()
        for g in self.opt.param_groups:
            g["lr"] = self.lr

    def _batches(self, n, shuffle):
        idx = np.random.default_rng(self.seed).permutation(n) if shuffle else np.arange(n)
        for i in range(0, n, self.bs):
            yield idx[i:i + self.bs]

    def fit(self, Xc, Xcat, y, Xc_val=None, Xcat_val=None, y_val=None):
        self._build()
        Xc = torch.as_tensor(Xc, dtype=torch.float32)
        Xcat = (torch.as_tensor(Xcat, dtype=torch.long)
                if self.cat_cardinalities else None)
        y_np = np.asarray(y, dtype=np.float32)
        yt = torch.from_numpy(y_np)
        pos = float(y_np.mean())
        pw = torch.tensor((1 - pos) / max(pos, 1e-6), device=self.device)
        best, bad, best_state = np.inf, 0, None
        for ep in range(self.epochs):
            self.model.train()
            tot = 0.0
            for b in self._batches(len(yt), True):
                xb = Xc[b].to(self.device)
                cb = Xcat[b].to(self.device) if Xcat is not None else None
                out = self.model(xb, cb).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(
                    out, yt[b].to(self.device), pos_weight=pw)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.opt.step()
                tot += float(loss.detach()) * len(b)
            tr_loss = tot / len(yt)
            msg = f"    ep{ep + 1:02d} train_loss {tr_loss:.4f}"
            if y_val is not None:
                pv = np.clip(self.predict_proba(Xc_val, Xcat_val), 1e-6, 1 - 1e-6)
                yv = np.asarray(y_val, dtype=np.float64)
                vl = float(-np.mean(yv * np.log(pv) + (1 - yv) * np.log(1 - pv)))
                msg += f"  val_logloss {vl:.4f}"
                if vl < best - 1e-4:
                    best, bad = vl, 0
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in self.model.state_dict().items()}
                else:
                    bad += 1
            if self.verbose:
                print(msg, flush=True)
            if y_val is not None and bad >= self.patience:
                break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict_proba(self, Xc, Xcat=None):
        self.model.eval()
        Xc = torch.as_tensor(Xc, dtype=torch.float32)
        Xcat = (torch.as_tensor(Xcat, dtype=torch.long)
                if (Xcat is not None and self.cat_cardinalities) else None)
        out = []
        for i in range(0, len(Xc), 4096):
            xb = Xc[i:i + 4096].to(self.device)
            cb = Xcat[i:i + 4096].to(self.device) if Xcat is not None else None
            out.append(torch.sigmoid(self.model(xb, cb).squeeze(-1)).cpu().numpy())
        return np.concatenate(out)


class CatCodec:
    """Fit categorical codes on train; unseen levels map to a reserved index."""

    def __init__(self, cat):
        self.cat = list(cat)

    def fit(self, df):
        self.maps_, self.card_ = {}, []
        for c in self.cat:
            lv = pd.Index(df[c].astype("string").fillna("<MISSING>").unique())
            self.maps_[c] = {v: i for i, v in enumerate(lv)}
            self.card_.append(len(lv) + 1)          # +1 for unseen
        return self

    def transform(self, df):
        if not self.cat:
            return None
        cols = []
        for j, c in enumerate(self.cat):
            s = df[c].astype("string").fillna("<MISSING>")
            cols.append(s.map(self.maps_[c]).fillna(self.card_[j] - 1)
                        .astype("int64").values)
        return np.stack(cols, 1)
