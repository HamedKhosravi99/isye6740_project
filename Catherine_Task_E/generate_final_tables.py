"""Generate final Person E report tables from saved evaluation results."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "Catherine_Task_E/evaluation"
OUT = ROOT / "Catherine_Task_E/tables"
OUT.mkdir(parents=True, exist_ok=True)

source = EVAL / "convlstm_temporal_all_horizons_bar_summary.csv"
df = pd.read_csv(source)

required = {
    "horizon", "model_a", "model_b",
    "rmse_a", "rmse_b", "difference",
    "ci_low", "ci_high", "p",
}

missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing CSV columns: {missing}")


def make_table(model_a, model_b, filename, title, figure):
    data = df.loc[
        (df["model_a"] == model_a)
        & (df["model_b"] == model_b)
    ].sort_values("horizon")

    if len(data) != 5:
        raise ValueError(
            f"Expected five horizons for {model_a} vs {model_b}, "
            f"found {len(data)}"
        )

    lines = [
        f"# {title}",
        "",
        "Three-seed validation comparison. "
        "Lower county-macro RMSE is better.",
        "",
        f"| Horizon | {model_a} RMSE | {model_b} RMSE "
        "| Difference (A − B) | 95% CI | p-value |",
        "|---|---:|---:|---:|---|---:|",
    ]

    for _, row in data.iterrows():
        lines.append(
            f"| H{int(row['horizon'])} "
            f"| {row['rmse_a']:.4f} "
            f"| {row['rmse_b']:.4f} "
            f"| {row['difference']:+.4f} "
            f"| [{row['ci_low']:.4f}, {row['ci_high']:.4f}] "
            f"| {row['p']:.4g} |"
        )

    lines += [
        "",
        "**Note:** The displayed p-values are unadjusted. "
        "Interpret multiple horizon comparisons with "
        "appropriate multiplicity correction.",
        "",
        f"**Related figure:** `../figures/{figure}.pdf`",
        "",
        "**Source:** "
        "`../evaluation/convlstm_temporal_all_horizons_bar_summary.csv`",
        "",
    ]

    path = OUT / filename
    path.write_text("\n".join(lines))
    print("Saved:", path)


make_table(
    "ConvLSTM 3x3",
    "ConvLSTM 1x1",
    "table5_convlstm_ablation.md",
    "Table 5. ConvLSTM Spatial Ablation Across Horizons",
    "fig9_convlstm_k3_vs_k1_all_horizons",
)

make_table(
    "LSTM",
    "TCN",
    "table6_lstm_tcn.md",
    "Table 6. Per-County Temporal LSTM vs TCN",
    "fig10_lstm_vs_tcn_all_horizons",
)

make_table(
    "ConvLSTM 3x3",
    "LSTM",
    "table7_convlstm_vs_lstm.md",
    "Table 7. Spatial ConvLSTM vs Temporal LSTM",
    "fig11_convlstm_vs_lstm_all_horizons",
)

# This table is a reproducibility checklist.
# Do not invent parameter counts or training durations.
compute_table = """# Table 8. Model Compute and Reproducibility

| Model | Parameters | Epochs / SVI steps | Seeds | Hardware | Training time |
|---|---:|---|---|---|---|
| ConvLSTM 3x3 | To verify | 20 epochs | 42, 123, 456 | NVIDIA GPU | To verify |
| ConvLSTM 1x1 | To verify | 20 epochs | 42, 123, 456 | NVIDIA GPU | To verify |
| U-Net 3x3 | To verify | 20 epochs | 42, 123, 456 | NVIDIA GPU | To verify |
| U-Net 1x1 | To verify | 20 epochs | 42, 123, 456 | NVIDIA GPU | To verify |
| LSTM | To verify | 20 epochs | 42, 123, 456 | NVIDIA GPU | To verify |
| TCN | To verify | 20 epochs | 42, 123, 456 | NVIDIA GPU | To verify |
| Bayesian county IND / BYM | Model-dependent | 500 SVI steps | Single fitted run | CPU | To verify |
| Bayesian region IND / BYM | Model-dependent | 500 SVI steps | Single fitted run | CPU | To verify |

**Spatial hold-out:** Five folds, one seed (42), 20 epochs,
withheld target labels for held-out and buffer counties.

**Note:** Hardware, parameter counts, and training times must
be verified against the corresponding model scripts and logs.
Do not report estimated values as measured compute costs.
"""

path = OUT / "table8_compute_cost.md"
path.write_text(compute_table)
print("Saved:", path)

print("\nAll four tables generated.")
