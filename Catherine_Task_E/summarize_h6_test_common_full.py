"""Summarize H6 2022 test_common performance for six neural configurations."""

from pathlib import Path
import pandas as pd
from src.score import score

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "results/preds"
OUT = ROOT / "Catherine_Task_E/tables"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = {
    "ConvLSTM 3x3": "convlstm_k3-e20",
    "ConvLSTM 1x1": "convlstm_k1-e20",
    "U-Net 3x3": "unet_k3-e20",
    "U-Net 1x1": "unet_k1-e20",
    "LSTM": "lstm_e20",
    "TCN": "tcn_e20",
}

SEEDS = (42, 123, 456)
rows = []

for name, prefix in MODELS.items():
    paths = [
        PRED / f"{prefix}__H6__test_common__s{seed}.parquet"
        for seed in SEEDS
    ]

    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    print(f"Scoring {name}...", flush=True)

    result = score(
        paths,
        horizon=6,
        split="test_common",
        n_boot=1000,
        allow_partial=False,
    )

    rmse = result.summary.loc["rmse"]

    rows.append({
        "Model": name,
        "RMSE (mm)": float(rmse["value"]),
        "CI Low": float(rmse["ci_low"]),
        "CI High": float(rmse["ci_high"]),
        "Worst County": str(rmse["worst_county"]),
        "Worst-County RMSE (mm)": float(rmse["worst_value"]),
        "Seeds": len(SEEDS),
    })

df = pd.DataFrame(rows)
df = df.sort_values("RMSE (mm)").reset_index(drop=True)

csv_path = OUT / "table10_h6_test_common_full.csv"
md_path = OUT / "table10_h6_test_common_full.md"

for path in (csv_path, md_path):
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite: {path}")

df.to_csv(csv_path, index=False)

with md_path.open("w") as f:
    f.write("# Table 10. H6 Test Common Performance (2022)\n\n")
    f.write(
        "Out-of-time evaluation using the shared 2022 test_common "
        "origins and county-macro aggregation. Three fixed seeds "
        "per model; lower RMSE is better.\n\n"
    )
    f.write(
        "| Model | RMSE (mm) | 95% CI | Worst County "
        "| Worst-County RMSE (mm) | Seeds |\n"
    )
    f.write("|---|---:|---|---|---:|---:|\n")

    for _, row in df.iterrows():
        f.write(
            f"| {row['Model']} "
            f"| {row['RMSE (mm)']:.4f} "
            f"| [{row['CI Low']:.4f}, {row['CI High']:.4f}] "
            f"| {row['Worst County']} "
            f"| {row['Worst-County RMSE (mm)']:.4f} "
            f"| {row['Seeds']} |\n"
        )

    f.write(
        "\n**Note:** All model checkpoints were fixed before "
        "this test evaluation. ConvLSTM H6 checkpoints were "
        "regenerated using the established training configuration. "
        "The separate spatial hold-out results are not pooled here.\n"
    )

print("\n=== FINAL H6 TEST COMMON RESULTS ===")
print(df.to_string(index=False))
print("\nSaved:", csv_path)
print("Saved:", md_path)
