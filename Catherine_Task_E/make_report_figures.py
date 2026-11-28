"""Create publication-ready figures for Person E's report."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "Catherine_Task_E/evaluation"
OUT = ROOT / "Catherine_Task_E/figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "figure.dpi": 140,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save(fig, name):
    fig.savefig(
        OUT / f"{name}.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        OUT / f"{name}.png",
        bbox_inches="tight",
        dpi=300,
    )
    plt.close(fig)
    print("Saved:", name + ".pdf / .png")


# ============================================================
# Figure 1: U-Net spatial ablation across forecast horizons
# ============================================================

unet = pd.read_csv(
    EVAL / "unet_k3_vs_k1_all_horizons_val.csv"
).sort_values("horizon")

h = unet["horizon"].to_numpy()
spatial_rmse = unet["spatial_rmse"].to_numpy()
control_rmse = unet["no_space_rmse"].to_numpy()
diff = unet["diff"].to_numpy()
ci_low = unet["ci_low"].to_numpy()
ci_high = unet["ci_high"].to_numpy()

# Check uncertainty interval ordering.
assert np.all(ci_low <= diff)
assert np.all(diff <= ci_high)

fig, axes = plt.subplots(
    1, 2, figsize=(11.5, 4.3),
    gridspec_kw={"width_ratios": [1, 1.1]},
)

ax = axes[0]

ax.plot(
    h, spatial_rmse,
    marker="o", linewidth=2,
    label="Spatial U-Net (3x3)",
)
ax.plot(
    h, control_rmse,
    marker="s", linewidth=2,
    label="Pointwise U-Net (1x1)",
)

ax.set_xticks(h)
ax.set_xlabel("Forecast horizon (hours)")
ax.set_ylabel("County-macro RMSE (mm)")
ax.set_title("(A) Forecasting performance")
ax.legend(frameon=False, fontsize=9)
ax.grid(alpha=0.2)

ax = axes[1]

asymmetric_error = np.vstack([
    diff - ci_low,
    ci_high - diff,
])

ax.errorbar(
    h, diff,
    yerr=asymmetric_error,
    fmt="o",
    capsize=5,
    linewidth=1.5,
    markersize=6,
)

ax.axhline(
    0, color="black",
    linewidth=1, linestyle="--",
)

ax.set_xticks(h)
ax.set_xlabel("Forecast horizon (hours)")
ax.set_ylabel("RMSE difference: 3x3 - 1x1 (mm)")
ax.set_title("(B) Spatial benefit with 95% CI")
ax.grid(axis="y", alpha=0.2)

# H1 is the only horizon significant after
# Holm correction of five RMSE comparisons.
ax.annotate(
    "H1: Holm-significant",
    xy=(1, float(diff[0])),
    xytext=(4, float(diff.min()) - 0.035),
    arrowprops={"arrowstyle": "->", "lw": 0.8},
    fontsize=8,
)

fig.suptitle(
    "U-Net Spatial Ablation Across Forecast Horizons",
    fontsize=14,
    fontweight="bold",
)

fig.text(
    0.5, 0.005,
    "2021 validation | 3 seeds | 20 epochs | "
    "Negative differences favor spatial convolution",
    ha="center", fontsize=9,
)

fig.tight_layout(rect=[0, 0.045, 1, 0.94])

save(fig, "fig1_unet_horizon_ablation")


# ============================================================
# Figure 2: Five-fold zero-shot spatial hold-out
# ============================================================

holdout = pd.read_csv(
    EVAL
    / "convlstm_spatialholdout_k3_vs_k1_H6_test_common.csv",
    index_col=0,
)

rmse = holdout.loc["rmse"]

a = float(rmse["a"])
b = float(rmse["b"])
d = float(rmse["diff"])
lo = float(rmse["ci_low"])
hi = float(rmse["ci_high"])
p = float(rmse["p"])

fig, axes = plt.subplots(
    1, 2, figsize=(10.8, 4.2),
    gridspec_kw={"width_ratios": [1, 1.2]},
)

ax = axes[0]

bars = ax.bar(
    ["Spatial\nConvLSTM (3x3)",
     "Pointwise\nConvLSTM (1x1)"],
    [a, b],
    width=0.58,
)

ax.set_ylim(0, max(a, b) * 1.2)
ax.set_ylabel("County-macro RMSE (mm)")
ax.set_title("(A) Held-out county performance")

for bar, value in zip(bars, [a, b]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.035,
        f"{value:.4f}",
        ha="center",
        va="bottom",
        fontsize=10,
    )

ax = axes[1]

ax.errorbar(
    [d], [0],
    xerr=[[d - lo], [hi - d]],
    fmt="o",
    capsize=7,
    markersize=8,
)

ax.axvline(
    0, color="black",
    linewidth=1, linestyle="--",
)

ax.set_yticks([])
ax.set_xlabel("RMSE difference: 3x3 - 1x1 (mm)")
ax.set_title("(B) Paired spatial effect with 95% CI")

ax.set_xlim(
    min(lo, 0) - 0.015,
    max(hi, 0) + 0.015,
)

ax.text(
    0.5, 0.12,
    f"Difference = {d:+.4f} mm\n"
    f"95% CI [{lo:.4f}, {hi:.4f}]\n"
    f"p = {p:.3f}",
    transform=ax.transAxes,
    ha="center",
    fontsize=10,
)

ax.grid(axis="x", alpha=0.2)

fig.suptitle(
    "Zero-Shot Forecasting on Spatially Held-Out Counties",
    fontsize=14,
    fontweight="bold",
)

fig.text(
    0.5, 0.005,
    "2022 test_common | H6 | 5 spatial folds | "
    "159 held-out counties | seed 42",
    ha="center",
    fontsize=9,
)

fig.tight_layout(rect=[0, 0.05, 1, 0.94])

save(fig, "fig2_spatial_holdout_h6")


# ============================================================
# Figure 3: Hierarchical Bayesian model comparison
# Values from the final H6 validation model comparisons.
# ============================================================

names = [
    "County IND",
    "County BYM",
    "Region + IND",
    "Region + BYM",
]

bayes_rmse = np.array([
    1.898998044306054,
    1.899886341468159,
    1.902222045904186,
    1.9018277650974194,
])

bayes_brier = np.array([
    0.087010,
    0.086995,
    0.08554532974935691,
    0.0855275762433992,
])

positions = np.arange(len(names))

fig, axes = plt.subplots(
    1, 2, figsize=(11.5, 4.4),
)

ax = axes[0]

ax.scatter(
    positions, bayes_rmse,
    s=70, zorder=3,
)

ax.plot(
    positions, bayes_rmse,
    linewidth=1, alpha=0.4,
)

ax.set_xticks(positions, names, rotation=17)
ax.set_ylabel("County-macro RMSE (mm)")
ax.set_title("(A) Precipitation amount")
ax.grid(axis="y", alpha=0.2)

ax.set_ylim(
    bayes_rmse.min() - 0.0025,
    bayes_rmse.max() + 0.0025,
)

for i, value in enumerate(bayes_rmse):
    ax.annotate(
        f"{value:.4f}",
        (i, value),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        fontsize=8,
    )

ax = axes[1]

ax.scatter(
    positions, bayes_brier,
    s=70, zorder=3,
)

ax.plot(
    positions, bayes_brier,
    linewidth=1, alpha=0.4,
)

ax.set_xticks(positions, names, rotation=17)
ax.set_ylabel("Occurrence Brier score")
ax.set_title("(B) Probability of rainfall > 1 mm")
ax.grid(axis="y", alpha=0.2)

ax.set_ylim(
    bayes_brier.min() - 0.0015,
    bayes_brier.max() + 0.0015,
)

for i, value in enumerate(bayes_brier):
    ax.annotate(
        f"{value:.5f}",
        (i, value),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        fontsize=8,
    )

fig.suptitle(
    "Hierarchical Bayesian Hurdle Ablation",
    fontsize=14,
    fontweight="bold",
)

fig.text(
    0.5, 0.005,
    "2021 validation | H6 | Single SVI fit per model | "
    "Both panels use expanded y-axes",
    ha="center",
    fontsize=9,
)

fig.tight_layout(rect=[0, 0.055, 1, 0.94])

save(fig, "fig3_bayesian_hierarchy")

print("\nAll report figures generated successfully.")
