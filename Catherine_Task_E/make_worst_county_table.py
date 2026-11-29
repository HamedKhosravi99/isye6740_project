"""Create H6 validation worst-county comparison using shared scorer."""

from pathlib import Path
import pandas as pd
from src.score import score

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "results/preds"
OUT = ROOT / "Catherine_Task_E/tables"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = {
    "ConvLSTM 3x3":
        "convlstm_k3-e20__H6__val__s*.parquet",
    "ConvLSTM 1x1":
        "convlstm_k1-e20__H6__val__s*.parquet",
    "U-Net 3x3":
        "unet_k3-e20__H6__val__s*.parquet",
    "U-Net 1x1":
        "unet_k1-e20__H6__val__s*.parquet",
    "LSTM":
        "lstm_e20__H6__val__s*.parquet",
    "TCN":
        "tcn_e20__H6__val__s*.parquet",
    "Bayesian County IND":
        "bayes_hier-ind-svi500__H6__val__s0.parquet",
    "Bayesian County BYM":
        "bayes_hier-bym-svi500__H6__val__s0.parquet",
    "Bayesian Region IND":
        "bayes_region-ind-svi500__H6__val__s0.parquet",
    "Bayesian Region BYM":
        "bayes_region-bym-svi500__H6__val__s0.parquet",
}

rows = []

for model_name, pattern in MODELS.items():
    paths = sorted(PRED.glob(pattern))

    if not paths:
        print(f"SKIPPED: {model_name} (no prediction files)")
        continue

    print(f"Scoring {model_name}: {len(paths)} file(s)", flush=True)

    result = score(
        paths if len(paths) > 1 else paths[0],
        horizon=6,
        split="val",
        n_boot=100,
        allow_partial=True,
    )

    # score() returns a Score object, not a DataFrame.
    rmse = result.summary.loc["rmse"]

    rows.append({
        "Model": model_name,
        "Macro RMSE (mm)": float(rmse["value"]),
        "Worst County": str(rmse["worst_county"]),
        "Worst-County RMSE (mm)": float(rmse["worst_value"]),
        "Prediction Files": len(paths),
    })

df = pd.DataFrame(rows)

csv_path = OUT / "table9_worst_county_H6_val.csv"
md_path = OUT / "table9_worst_county_H6_val.md"

df.to_csv(csv_path, index=False)

with md_path.open("w") as f:
    f.write("# Table 9. Worst-County Performance at H6\n\n")
    f.write(
        "Validation results using the project's shared scorer. "
        "Lower RMSE is better.\n\n"
    )
    f.write(
        "| Model | Macro RMSE (mm) | Worst County "
        "| Worst-County RMSE (mm) | Prediction Files |\n"
    )
    f.write("|---|---:|---|---:|---:|\n")

    for _, row in df.iterrows():
        f.write(
            f"| {row['Model']} "
            f"| {row['Macro RMSE (mm)']:.4f} "
            f"| {row['Worst County']} "
            f"| {row['Worst-County RMSE (mm)']:.4f} "
            f"| {row['Prediction Files']} |\n"
        )

    f.write(
        "\n**Notes:**\n\n"
        "- All models are evaluated on the H6 validation split.\n"
        "- Worst county is identified separately for each model.\n"
        "- Neural models use three seeds where available; "
        "Bayesian models use a single SVI fit.\n"
        "- Worst-county RMSE is descriptive and is not "
        "a paired statistical comparison.\n"
        "- This table does not include the separate "
        "2022 spatial hold-out experiment.\n"
    )

print("\n=== WORST-COUNTY COMPARISON ===")
print(df.to_string(index=False))

print("\nSaved:", csv_path)
print("Saved:", md_path)
