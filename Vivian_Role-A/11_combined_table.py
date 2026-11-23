"""The cross-family table: the shared scorer over every prediction file in results/preds/.

    python Vivian_Role-A/11_combined_table.py                 # test_common
    python Vivian_Role-A/11_combined_table.py spatial         # or any other split

Run it again whenever another role's prediction files land on main — it picks up whatever is
there. Each model's seeds are averaged; a file that fails the shared validation (missing rows,
shifted labels) is listed, not scored.

Also the with-space vs control contrast of every family whose files are present, at 6 h, with
Holm over the contrasts found. Add a family's pair to SPACE_VS_CONTROL when its files arrive
(names as in results/preds/<family>_<variant>__H…).

Outputs: results/combined_<split>.csv, results/combined_contrasts_<split>.csv,
results/COMBINED_<split>.md.
"""
from __future__ import annotations

import sys

import pandas as pd

from common import RESULTS, S, contrast, log, md_table

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "test_common"

# (with space, its own no-space control) — the pre-registered within-family contrasts
SPACE_VS_CONTROL = [
    (("hgb", "local"), ("hgb", "own")), (("hgb", "global"), ("hgb", "own")),
    (("hgb", "both"), ("hgb", "own")),
    (("glm", "both"), ("glm", "own")), (("moe", "regime"), ("glm", "own")),
    (("lowrank", "var"), ("glm", "own")),
    (("lgbm", "nearest"), ("lgbm", "own")), (("lgbm", "upwind"), ("lgbm", "own")),
    (("rf", "nearest"), ("rf", "own")), (("tabicl", "nearest"), ("tabicl", "own")),
    (("transformer", "spatial"), ("transformer", "own")),
    (("transformer", "wca"), ("transformer", "own")),
    (("gcn-iso", "lstm"), ("gcn-identity", "lstm")), (("gcn-wind", "lstm"), ("gcn-identity", "lstm")),
    (("convlstm", "k3"), ("convlstm", "k1")), (("unet", "k3"), ("unet", "k1")),
]


def main(split: str):
    groups: dict[tuple, list] = {}
    for path in sorted(S.PRED_DIR.glob("*.parquet")):
        try:
            m = S.parse_name(path)
        except ValueError:
            continue
        if m["split"] == split:
            groups.setdefault((m["family"], m["variant"], m["horizon"]), []).append(path)
    rows, bad = [], []
    for (family, variant, horizon), paths in groups.items():
        try:
            s = S.score(paths).summary
        except Exception as e:                               # a file the shared checks reject
            bad.append({"file": paths[0].name, "problem": str(e).splitlines()[0][:120]})
            continue
        row = {"family": family, "variant": variant, "horizon": horizon, "seeds": len(paths)}
        for k in ("brier", "auroc", "auprc", "rmse"):
            if k in s.index:
                row[k] = s.loc[k, "value"]
                row[f"{k}_lo"], row[f"{k}_hi"] = s.loc[k, ["ci_low", "ci_high"]]
        if "brier" in s.index:
            row["worst_county_brier"] = s.loc["brier", "worst_value"]
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(["horizon", "brier"])
    table.to_csv(RESULTS / f"combined_{split}.csv", index=False)
    log(f"{len(table)} models scored on {split}; {len(bad)} rejected")

    crow = []
    for a, b in SPACE_VS_CONTROL:
        if (a[0], a[1], 6) in groups and (b[0], b[1], 6) in groups:
            crow += [r for r in contrast(a, b, 6, split) if r["metric"] in ("brier", "rmse")]
    con = pd.DataFrame(crow)
    if len(con):
        con["p_holm"] = S.holm(con["p"].to_numpy())
        con.to_csv(RESULTS / f"combined_contrasts_{split}.csv", index=False)

    out = [f"# Combined table — {split}\n",
           "Shared scorer: per county, then averaged; 95 % intervals from the weekly block "
           "bootstrap. Sorted by Brier within each horizon. Families present: "
           + ", ".join(sorted(table["family"].unique())) + ".\n"]
    for h, g in table.groupby("horizon"):
        g = g.assign(model=g["family"] + "_" + g["variant"])
        out += [f"\n## {h} h\n", md_table(g[["model", "seeds", "brier", "brier_lo", "brier_hi", "auroc",
                                             "auprc", "rmse", "worst_county_brier"]], "{:.4f}")]
    if len(con):
        t = con.assign(contrast=con["a"] + " − " + con["b"])[
            ["contrast", "metric", "value_a", "value_b", "diff", "ci_low", "ci_high", "p", "p_holm"]]
        out += ["\n## With space vs each family's own control, 6 h (negative = space helps)\n",
                md_table(t, "{:.4f}")]
    if bad:
        out += ["\n## Files not scored\n", md_table(pd.DataFrame(bad))]
    (RESULTS / f"COMBINED_{split}.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main(SPLIT)
