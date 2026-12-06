"""Role D — graph neural networks: an LSTM per county, then graph layers across counties.

    z_i  = LSTM(x_i[72 h × 8 channels]) + Linear(static_i, time)        per-county encoder
    z    ← z + Proj(Σ_j A_ij · V(LN z_j))                                graph layer (× 2)
    z    ← z + FF(z)
    p, μ = HurdleHead(z_i)

The variants differ only in A, the matrix that says which counties a county listens to:

    own       A = I                     no-space control: every county hears only itself
    gcn       A = D^-½ (A_dist + I) D^-½  fixed, isotropic: Gaussian distance weights ≤ 100 km
    gcn-wind  A = rownorm(W_t + I)      fixed, directed, re-computed every origin from the wind:
                                         W_t[i, j] = max(0, cos(towards j, upwind of i))·exp(−(d/50)²)
    gat       A = softmax_j(e_ij)        learned per sample (GATv2 scoring), 4 heads, over the
                                         counties within 100 km plus itself

With A = I every variant reduces to the same per-county network (attention on self only is
exactly 1), so `own` is the identity-adjacency control for all three and has the same
parameters. Two graph layers with residual connections, as the plan says: deeper GCNs
oversmooth. Dense 159 × 159 matrices; no graph library.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.heads import HurdleHead

VARIANTS = ("own", "gcn", "gcn-wind", "gat")


class GraphBlock(nn.Module):
    """One message-passing layer plus a feed-forward layer, both residual (pre-norm)."""

    def __init__(self, width: int, heads: int, dropout: float, attention: bool):
        super().__init__()
        self.heads, self.attention = heads, attention
        self.norm = nn.LayerNorm(width)
        self.value = nn.Linear(width, width)
        if attention:                          # GATv2: e_ij = aᵀ LeakyReLU(W_l z_i + W_r z_j)
            self.left = nn.Linear(width, width)
            self.score = nn.Parameter(torch.randn(heads, width // heads) * (width // heads) ** -0.5)
        self.proj = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(2 * width, width))

    def forward(self, z, adj=None, mask=None):
        b, n, w = z.shape
        v = self.value(self.norm(z))                                    # [b, n, w]
        if self.attention:
            hd = w // self.heads
            vl = self.left(self.norm(z)).view(b, n, 1, self.heads, hd)
            vr = v.view(b, 1, n, self.heads, hd)
            e = (F.leaky_relu(vl + vr, 0.2) * self.score).sum(-1)       # [b, n, n, heads]
            e = e.masked_fill(~mask[None, :, :, None], float("-inf"))
            alpha = self.drop(e.softmax(dim=2))
            self.last_attention = alpha.detach()
            m = torch.einsum("bijh,bjhd->bihd", alpha, v.view(b, n, self.heads, hd)).reshape(b, n, w)
        elif adj is None:                                               # identity adjacency
            m = v
        else:                                                           # [n, n] or [b, n, n]
            m = adj @ v
        z = z + self.drop(self.proj(m))
        return z + self.ff(z)


class GraphLSTM(nn.Module):
    def __init__(self, variant: str, threshold: float, width: int = 64, layers: int = 2,
                 heads: int = 4, dropout: float = 0.1, channels: int = 8, static_dim: int = 6):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant, self.width = variant, width
        self.lstm = nn.LSTM(channels, width, batch_first=True)
        self.context = nn.Linear(static_dim + 4, width)
        self.blocks = nn.ModuleList(GraphBlock(width, heads, dropout, variant == "gat")
                                    for _ in range(layers))
        self.head = HurdleHead(width, threshold)

    def forward(self, x, time, static, adj=None, mask=None):
        """x [b, n, 72, 8] · time [b, 4] · static [n, 6] · adj [n, n] or [b, n, n] · mask [n, n]."""
        b, n, t, f = x.shape
        _, (h, _) = self.lstm(x.reshape(b * n, t, f))
        z = h[-1].reshape(b, n, self.width)
        ctx = torch.cat((static[None].expand(b, -1, -1), time[:, None].expand(-1, n, -1)), -1)
        z = z + self.context(ctx)
        for block in self.blocks:
            z = block(z, adj if self.variant in ("gcn", "gcn-wind") else None,
                      mask if self.variant == "gat" else None)
        return self.head(z)
