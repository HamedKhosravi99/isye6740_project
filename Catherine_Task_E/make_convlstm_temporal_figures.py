"""Make dedicated ConvLSTM and temporal baseline comparison figures."""

from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.score import compare

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "results/preds"
EVAL = ROOT / "Catherine_Task_E/evaluation"
FIG = ROOT / "Catherine_Task_E/figures"

EVAL.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

HORIZONS = [1, 3, 6, 12, 24]
SEEDS = [42, 123, 456]

MODEL_FILES = {
    "ConvLSTM 3x3": "convlstm_k3-e20",
    "ConvLSTM 1x1": "convlstm_k1-e20",
    "LSTM": "lstm_e20",
    "TCN": "tcn_e20",
}

COLORS = {
    "ConvLSTM 3x3": "#4CAF50",
    "ConvLSTM 1x1": "#438FC3",
    "LSTM": "#F28E35",
    "TCN": "#9A73B8",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})


def get_files(name, horizon):
    prefix = MODEL_FILES[name]

    paths = [
        PRED / f"{prefix}__H{horizon}__val__s{seed}.parquet"
        for seed in SEEDS
    ]

    missing = [str(p) for p in paths if not p.exists()]

    if missing:
        raise FileNotFoundError(
            "Missing prediction files:\n" + "\n".join(missing)
        )

    return paths


COMPARISONS = [
    ("ConvLSTM 3x3", "ConvLSTM 1x1"),
    ("LSTM", "TCN"),
    ("ConvLSTM 3x3", "LSTM"),
]

rows = []

for a_name, b_name in COMPARISONS:
    for horizon in HORIZONS:

        print(
            f"Evaluating H{horizon}: {a_name} vs {b_name}",
            flush=True,
        )

        a_files = get_files(a_name, horizon)
        b_files = get_files(b_name, horizon)

        result = compare(
            a_files,
            b_files,
            horizon=horizon,
            split="val",
            n_boot=100,
            allow_partial=True,
        )

        rmse = result.loc["rmse"]

        rows.append({
            "horizon": horizon,
            "model_a": a_name,
            "model_b": b_name,
            "rmse_a": float(rmse["a"]),
            "rmse_b": float(rmse["b"]),
            "difference": float(rmse["diff"]),
            "ci_low": float(rmse["ci_low"]),
            "ci_high": float(rmse["ci_high"]),
            "p": float(rmse["p"]),
        })


summary = pd.DataFrame(rows)

csv_path = (
    EVAL / "convlstm_temporal_all_horizons_bar_summary.csv"
)

summary.to_csv(csv_path, index=False)

print("\n=== MODEL COMPARISONS ===")
print(summary.to_string(index=False))
print("\nSaved:", csv_path)


def save(fig, stem):
    fig.tight_layout()

    fig.savefig(
        FIG / f"{stem}.pdf",
        bbox_inches="tight",
    )

    fig.savefig(
        FIG / f"{stem}.png",
        bbox_inches="tight",
        dpi=300,
    )

    plt.close(fig)

    print("Saved:", stem + ".pdf and .png")


def grouped_bars(model_a, model_b, title, filename):

    data = summary[
        (summary["model_a"] == model_a)
        & (summary["model_b"] == model_b)
    ].sort_values("horizon")

    if len(data) != len(HORIZONS):
        raise RuntimeError(
            f"Incomplete horizon coverage: {model_a} vs {model_b}"
        )

    x = np.arange(len(HORIZONS))
    width = 0.36

    values_a = data["rmse_a"].to_numpy()
    values_b = data["rmse_b"].to_numpy()

    fig, ax = plt.subplots(figsize=(10.5, 5.1))

    bars_a = ax.bar(
        x - width / 2,
        values_a,
        width,
        label=model_a,
        color=COLORS[model_a],
        edgecolor="black",
        linewidth=0.5,
    )

    bars_b = ax.bar(
        x + width / 2,
        values_b,
        width,
        label=model_b,
        color=COLORS[model_b],
        edgecolor="black",
        linewidth=0.5,
    )

    for bars in [bars_a, bars_b]:
        for bar in bars:
            height = bar.get_height()

            ax.annotate(
                f"{height:.3f}",
                (
                    bar.get_x() + bar.get_width() / 2,
                    height,
                ),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(
        x,
        [f"H{h}" for h in HORIZONS],
    )

    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel("County-macro RMSE (mm)")
    ax.set_title(title)

    ax.set_ylim(
        0,
        max(values_a.max(), values_b.max()) * 1.17,
    )

    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper left")

    save(fig, filename)


# Figure 9: Within-architecture spatial ablation.
grouped_bars(
    "ConvLSTM 3x3",
    "ConvLSTM 1x1",
    "ConvLSTM Spatial vs Pointwise Ablation",
    "fig9_convlstm_k3_vs_k1_all_horizons",
)

# Figure 10: Pure temporal reference.
grouped_bars(
    "LSTM",
    "TCN",
    "Per-County Temporal Baselines: LSTM vs TCN",
    "fig10_lstm_vs_tcn_all_horizons",
)

# Figure 11: Spatial model vs temporal reference.
grouped_bars(
    "ConvLSTM 3x3",
    "LSTM",
    "Spatial ConvLSTM vs Temporal LSTM",
    "fig11_convlstm_vs_lstm_all_horizons",
)

print("\nAll ConvLSTM and temporal figures generated.")
