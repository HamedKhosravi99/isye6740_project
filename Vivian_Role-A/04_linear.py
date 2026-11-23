"""Regime models and the N4 contrast with a linear model.

    python Vivian_Role-A/04_linear.py             # validation
    python Vivian_Role-A/04_linear.py --test      # test_common, once, after 07_freeze.py

One pooled model per feature set: logistic regression for occurrence, ridge for the amount.
Deterministic, so there are no seeds. Prediction files (family "glm" and "moe"):

  glm_own      the county's own 8 variables, calendar, static fields   — the no-space control
  glm_local    + rain at the 5 nearest cells
  glm_global   + regime probabilities, state EOF scores, statewide rain EOF scores
  glm_both     + local and global
  glm_regime   own + regime probabilities only        } what inside "global" carries the gain
  glm_state    own + state EOF scores only            } (6 h only)
  glm_grain    own + statewide rain EOF scores only   }
  glm_rainonly, glm_rainonly-regime, glm_rainonly-state   the regime-vs-raw-variables ladder,
               starting from the county's own rain history (6 h only)
  moe_regime   regime-gated mixture of experts: one glm_own per regime, mixed by the regime
               probabilities at the origin
"""
from __future__ import annotations

import sys

import pandas as pd

from common import RESULTS, data, log, require_frozen, save, score_row
from models import LinearSuite

ALL_H = ("own", "local", "global", "both", "regime")           # every horizon
ONLY_6 = ("state", "grain", "rainonly", "rainonly-regime", "rainonly-state")


def main(split: str):
    require_frozen(split)
    rows = []
    for h in data.HORIZONS:
        suite = LinearSuite(h)
        variants = ALL_H + (ONLY_6 if h == 6 else ())
        for v in variants:
            suite.fit(v)
            t, p, mu = suite.predict(v, split)
            save(t, p, mu, "glm", v)
            rows.append(score_row("glm", v, h, split))
        suite.fit_moe()
        t, p, mu = suite.predict_moe(split)
        save(t, p, mu, "moe", "regime")
        rows.append(score_row("moe", "regime", h, split))
        log(f"H={h}: " + "  ".join(f"{r['variant']} {r['brier']:.4f}" for r in rows[-len(variants) - 1:]))
        del suite
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"linear_scores_{split}.csv", index=False)
    print(df.pivot(index=["family", "variant"], columns="horizon", values="brier").round(4).to_string())
    print(df.pivot(index=["family", "variant"], columns="horizon", values="rmse").round(3).to_string())


if __name__ == "__main__":
    main("test_common" if "--test" in sys.argv else "val")
