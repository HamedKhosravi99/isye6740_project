"""Run paired comparisons on locked 2022 H6 test predictions."""

from pathlib import Path
import pandas as pd
from src.score import compare

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "results/preds"
OUT = ROOT / "Catherine_Task_E/tables"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = (42, 123, 456)

CONTRASTS = [
    ("ConvLSTM 3x3", "ConvLSTM 1x1",
     "convlstm_k3-e20", "convlstm_k1-e20"),
    ("U-Net 3x3", "U-Net 1x1",
     "unet_k3-e20", "unet_k1-e20"),
    ("LSTM", "TCN",
     "lstm_e20", "tcn_e20"),
    ("ConvLSTM 3x3", "LSTM",
     "convlstm_k3-e20", "lstm_e20"),
]

def paths_for(prefix):
    paths = [
        PRED / f"{prefix}__H6__test_common__s{s}.parquet"
        for s in SEEDS
    ]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths

rows = []

for name_a, name_b, prefix_a, prefix_b in CONTRASTS:
    print(f"Comparing {name_a} vs {name_b}...", flush=True)

    result = compare(
        paths_for(prefix_a),
        paths_for(prefix_b),
        horizon=6,
        split="test_common",
        n_boot=1000,
        allow_partial=False,
    )

    row = result.loc["rmse"]

    rows.append({
        "Comparison (A - B)": f"{name_a} - {name_b}",
        "RMSE Difference (mm)": float(row["diff"]),
        "95% CI Low": float(row["ci_low"]),
        "95% CI High": float(row["ci_high"]),
        "Raw p": float(row["p"]),
    })

df = pd.DataFrame(rows)

# Holm adjustment over the four specified RMSE contrasts.
pvalues = df["Raw p"].to_numpy()
order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
adjusted = [0.0] * len(pvalues)
running = 0.0

for rank, idx in enumerate(order):
    running = max(
        running,
        min(1.0, (len(pvalues) - rank) * pvalues[idx])
    )
    adjusted[idx] = running

df["Holm p"] = adjusted
df["Significant at 0.05"] = df["Holm p"] < 0.05

csv_path = OUT / "table11_h6_test_paired.csv"
md_path = OUT / "table11_h6_test_paired.md"

for path in (csv_path, md_path):
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite: {path}")

df.to_csv(csv_path, index=False)

with md_path.open("w") as f:
    f.write("# Table 11. H6 Test Common Paired Comparisons\n\n")
    f.write(
        "Paired weekly-block bootstrap, 1,000 resamples, "
        "three fixed seeds per model. Holm correction across "
        "the four specified RMSE comparisons.\n\n"
    )
    f.write(
        "| Comparison (A - B) | RMSE Difference (mm) "
        "| 95% CI | Raw p | Holm p | Significant |\n"
    )
    f.write("|---|---:|---|---:|---:|---|\n")

    for _, r in df.iterrows():
        f.write(
            f"| {r['Comparison (A - B)']} "
            f"| {r['RMSE Difference (mm)']:+.4f} "
            f"| [{r['95% CI Low']:.4f}, "
            f"{r['95% CI High']:.4f}] "
            f"| {r['Raw p']:.4g} "
            f"| {r['Holm p']:.4g} "
            f"| {'Yes' if r['Significant at 0.05'] else 'No'} |\n"
        )

    f.write(
        "\n**Note:** A negative RMSE difference favors model A. "
        "These comparisons use the same 2022 test_common origins "
        "and are separate from the spatial hold-out experiment.\n"
    )

print("\n=== FINAL PAIRED COMPARISONS ===")
print(df.to_string(index=False))
print("\nSaved:", csv_path)
print("Saved:", md_path)
