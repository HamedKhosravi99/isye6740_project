"""Hurdle head — an optional reference output layer (Phase 3, Drop 1).

Precipitation is zero-inflated: most 6-h windows are (almost) dry. A hurdle head separates
"does it rain more than the occurrence threshold?" from "how much?":

    p      = P(total > threshold)              → p_occ
    m_wet  = E[total | total > threshold]      ≥ threshold
    m_dry  = E[total | total ≤ threshold]      in [0, threshold]
    mu     = p · m_wet + (1 − p) · m_dry        → mu_total, the mean (what minimises RMSE)

The gate is the occurrence threshold (H / 6 mm), so p is exactly the p_occ the scorer expects.
A "> 0 mm" gate would mean little: it is open for 61 % of 6-h windows, nearly half of them
with less than 0.1 mm of ERA5 drizzle.

    head = HurdleHead(d_hidden, threshold_mm=d["threshold_mm"])
    out = head(h)                                   # h: [..., d_hidden]
    loss = hurdle_loss(out, y_total, threshold_mm=d["threshold_mm"])

For one model covering several horizons, predict 24 non-negative hourly increments
(softplus) and cumsum them, so totals never decrease with the horizon.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class HurdleHead(nn.Module):
    def __init__(self, d_in: int, threshold_mm: float):
        super().__init__()
        self.threshold = float(threshold_mm)
        self.out = nn.Linear(d_in, 3)

    def forward(self, h: torch.Tensor) -> dict:
        logit, a, b = self.out(h).unbind(-1)
        p = torch.sigmoid(logit)
        m_wet = self.threshold + F.softplus(a)
        m_dry = self.threshold * torch.sigmoid(b)
        return {"logit": logit, "p_occ": p, "m_wet": m_wet, "m_dry": m_dry,
                "mu_total": p * m_wet + (1 - p) * m_dry}


def hurdle_loss(out: dict, y_total: torch.Tensor, threshold_mm: float,
                amount_weight: float = 1.0) -> torch.Tensor:
    """BCE on occurrence plus the squared error of each branch on its own cases (mm²).
    Amounts are heavy-tailed; tune amount_weight on validation."""
    wet = y_total > threshold_mm
    bce = F.binary_cross_entropy_with_logits(out["logit"], wet.float())
    se = torch.where(wet, out["m_wet"] - y_total, out["m_dry"] - y_total) ** 2
    return bce + amount_weight * se.mean()
