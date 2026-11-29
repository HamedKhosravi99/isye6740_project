"""Create five report-style bar chart comparisons."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "Catherine_Task_E/evaluation"
OUT = ROOT / "Catherine_Task_E/figures"
OUT.mkdir(parents=True, exist_ok=True)

COLORS = {
    "spatial": "#4CAF50",
    "pointwise": "#438FC3",
    "temporal": "#F28E35",
    "county": "#438FC3",
    "region": "#4CAF50",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})


def save(fig, filename):
    fig.savefig(OUT / (filename + ".pdf"),
                bbox_inches="tight")
    fig.savefig(OUT / (filename + ".png"),
                bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved:", filename)


def finish(ax, ylabel):
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)


def labels(ax, bars, digits=4):
    for bar in bars:
        v = bar.get_height()
        ax.annotate(
            f"{v:.{digits}f}",
            xy=(bar.get_x() + bar.get_width() / 2, v),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=9, rotation=0,
        )


def metric_values(df, group, metric, names):
    data = df.loc[
        (df["group"] == group)
        & (df["metric"] == metric)
    ]
    lookup = dict(zip(data["model"], data["value"]))
    return np.array([lookup[n] for n in names], dtype=float)


unet = pd.read_csv(
    EVAL / "unet_k3_vs_k1_all_horizons_val.csv"
).sort_values("horizon")

scores = pd.read_csv(
    EVAL / "person_e_barchart_scores_H6_val.csv"
)

# ============================================================
# Figure 4: U-Net performance across five horizons
# ============================================================

fig, ax = plt.subplots(figsize=(10.2, 5))

horizons = unet["horizon"].astype(int).tolist()
x = np.arange(len(horizons))
w = 0.36

a = ax.bar(
    x - w/2, unet["spatial_rmse"], w,
    color=COLORS["spatial"],
    edgecolor="black", linewidth=0.5,
    label="U-Net 3x3",
)
b = ax.bar(
    x + w/2, unet["no_space_rmse"], w,
    color=COLORS["pointwise"],
    edgecolor="black", linewidth=0.5,
    label="U-Net 1x1",
)

labels(ax, a, 3)
labels(ax, b, 3)
ax.set_xticks(x, [f"H{h}" for h in horizons])
ax.set_xlabel("Forecast horizon")
finish(ax, "County-macro RMSE (mm)")
ax.set_ylim(0, max(unet["no_space_rmse"].max(),
                   unet["spatial_rmse"].max()) * 1.17)
ax.set_title("U-Net Spatial vs Pointwise Performance")
ax.legend(frameon=False)
fig.tight_layout()

save(fig, "fig4_unet_grouped_rmse")


# ============================================================
# Figure 5: Paired U-Net spatial effect with 95% CIs
# ============================================================

fig, ax = plt.subplots(figsize=(10.2, 5))

difference = unet["diff"].to_numpy(float)
lo = unet["ci_low"].to_numpy(float)
hi = unet["ci_high"].to_numpy(float)

colors = [
    COLORS["spatial"] if d < 0 else "#D84B4B"
    for d in difference
]

bars = ax.bar(
    x, difference, 0.62,
    color=colors,
    edgecolor="black", linewidth=0.5,
)

ax.errorbar(
    x, difference,
    yerr=np.vstack([difference - lo, hi - difference]),
    fmt="none", ecolor="black",
    elinewidth=1.2, capsize=5,
)

ax.axhline(0, color="black", linestyle="--", linewidth=1)
ax.set_xticks(x, [f"H{h}" for h in horizons])
ax.set_xlabel("Forecast horizon")
ax.set_ylabel("RMSE difference: 3x3 - 1x1 (mm)")
ax.set_title("U-Net Spatial Effect Across Forecast Horizons")
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)
fig.tight_layout()

save(fig, "fig5_unet_spatial_effect_ci")


# ============================================================
# Figure 6: Neural architectures on H6 validation
# ============================================================

names = [
    "ConvLSTM 3x3",
    "ConvLSTM 1x1",
    "U-Net 3x3",
    "U-Net 1x1",
    "LSTM",
    "TCN",
]

available = set(scores.loc[
    scores["group"] == "neural", "model"
])
names = [name for name in names if name in available]

if names:
    values = metric_values(scores, "neural", "rmse", names)

    bar_colors = [
        COLORS["spatial"] if "3x3" in name
        else COLORS["pointwise"] if "1x1" in name
        else COLORS["temporal"]
        for name in names
    ]

    fig, ax = plt.subplots(figsize=(10.6, 5))
    bars = ax.bar(
        np.arange(len(names)), values, 0.64,
        color=bar_colors,
        edgecolor="black", linewidth=0.5,
    )

    labels(ax, bars, 4)
    ax.set_xticks(
        np.arange(len(names)),
        names, rotation=18, ha="right",
    )
    finish(ax, "County-macro RMSE (mm)")
    ax.set_ylim(0, max(values) * 1.16)
    ax.set_title("Neural Architecture Comparison at H6")
    fig.tight_layout()

    save(fig, "fig6_neural_architectures_H6")


# ============================================================
# Figure 7: Four-panel Bayesian comparison
# ============================================================

bayes_names = [
    "County IND", "County BYM",
    "Region IND", "Region BYM",
]
metric_specs = [
    ("rmse", "(A) Precipitation RMSE", "RMSE (mm)", False),
    ("brier", "(B) Occurrence Brier Score", "Brier score", False),
    ("auroc", "(C) Occurrence AUROC", "AUROC", True),
    ("auprc", "(D) Occurrence AUPRC", "AUPRC", True),
]

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

for ax, (metric, title, ylabel, higher) in zip(
    axes.flat, metric_specs
):
    vals = metric_values(
        scores, "bayesian", metric, bayes_names
    )

    bar_colors = [
        COLORS["county"], COLORS["county"],
        COLORS["region"], COLORS["region"],
    ]

    bars = ax.bar(
        np.arange(4), vals, width=0.65,
        color=bar_colors,
        edgecolor="black", linewidth=0.5,
    )

    labels(ax, bars, 4)
    ax.set_xticks(
        np.arange(4),
        bayes_names,
        rotation=14,
        ha="right",
    )
    finish(ax, ylabel)
    ax.set_ylim(0, max(vals) * 1.16)
    ax.set_title(title)

fig.suptitle(
    "Hierarchical Bayesian H6 Validation Comparison",
    fontsize=15, fontweight="bold",
)
fig.tight_layout(rect=[0, 0, 1, 0.96])

save(fig, "fig7_bayesian_four_metrics")


# ============================================================
# Figure 8: Spatial hold-out RMSE and descriptive MAE
# ============================================================

holdout = pd.read_csv(
    EVAL / "convlstm_spatialholdout_k3_vs_k1_H6_test_common.csv",
    index_col=0,
)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

for ax, metric, title in [
    (axes[0], "rmse", "(A) County-Macro RMSE"),
    (axes[1], "mae", "(B) Mean Absolute Error"),
]:
    if metric not in holdout.index:
        ax.set_visible(False)
        continue

    row = holdout.loc[metric]
    values = [float(row["a"]), float(row["b"])]

    bars = ax.bar(
        ["ConvLSTM 3x3", "ConvLSTM 1x1"],
        values, width=0.55,
        color=[COLORS["spatial"],
               COLORS["pointwise"]],
        edgecolor="black", linewidth=0.5,
    )

    labels(ax, bars, 4)
    finish(ax, "Error (mm)")
    ax.set_ylim(0, max(values) * 1.18)
    ax.set_title(title)

fig.suptitle(
    "Zero-Shot Spatial Hold-Out: H6 Test Comparison",
    fontsize=14, fontweight="bold",
)
fig.tight_layout(rect=[0, 0, 1, 0.93])

save(fig, "fig8_spatial_holdout_bars")

print("\nAll comparison bar charts generated.")
