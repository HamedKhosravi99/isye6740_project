"""Prepare report chart scores using the shared evaluation code."""

from pathlib import Path
import pandas as pd
from src.score import compare

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "results/preds"
OUT = ROOT / "Catherine_Task_E/evaluation"
OUT.mkdir(parents=True, exist_ok=True)

metrics = ["rmse", "mae", "brier", "auroc", "auprc"]
rows = []


def prediction_files(pattern):
    matches = sorted(PRED.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No prediction files match: {pattern}"
        )
    return matches


def record(label, result, column, group):
    for metric in metrics:
        if metric in result.index:
            rows.append({
                "group": group,
                "model": label,
                "metric": metric,
                "value": float(result.loc[metric, column]),
            })


def evaluate_pair(
    a_label, a_pattern,
    b_label, b_pattern,
    group,
):
    a = prediction_files(a_pattern)
    b = prediction_files(b_pattern)

    print(f"\n{a_label}: {len(a)} file(s)")
    print(f"{b_label}: {len(b)} file(s)")

    result = compare(
        a, b,
        horizon=6,
        split="val",
        n_boot=100,
        allow_partial=True,
    )

    record(a_label, result, "a", group)
    record(b_label, result, "b", group)


# Three paired comparisons cover six neural architectures.
neural_pairs = [
    (
        "ConvLSTM 3x3",
        "convlstm_k3-e20__H6__val__s*.parquet",
        "ConvLSTM 1x1",
        "convlstm_k1-e20__H6__val__s*.parquet",
    ),
    (
        "U-Net 3x3",
        "unet_k3-e20__H6__val__s*.parquet",
        "U-Net 1x1",
        "unet_k1-e20__H6__val__s*.parquet",
    ),
    (
        "LSTM",
        "lstm_e20__H6__val__s*.parquet",
        "TCN",
        "tcn_e20__H6__val__s*.parquet",
    ),
]

for a_name, a_glob, b_name, b_glob in neural_pairs:
    try:
        evaluate_pair(
            a_name, a_glob,
            b_name, b_glob,
            "neural",
        )
    except FileNotFoundError as exc:
        print("SKIPPED:", exc)

# The four Bayesian specifications use the same H6 validation.
bayesian = [
    (
        "County IND",
        "bayes_hier-ind-svi500__H6__val__s0.parquet",
    ),
    (
        "County BYM",
        "bayes_hier-bym-svi500__H6__val__s0.parquet",
    ),
    (
        "Region IND",
        "bayes_region-ind-svi500__H6__val__s0.parquet",
    ),
    (
        "Region BYM",
        "bayes_region-bym-svi500__H6__val__s0.parquet",
    ),
]

for label, filename in bayesian[1:]:
    evaluate_pair(
        label, filename,
        bayesian[0][0], bayesian[0][1],
        "bayesian",
    )

summary = pd.DataFrame(rows)

# Remove duplicate reference-model rows.
summary = summary.drop_duplicates(
    subset=["group", "model", "metric"]
)

path = OUT / "person_e_barchart_scores_H6_val.csv"
summary.to_csv(path, index=False)

print("\n=== H6 SCORE SUMMARY ===")
print(
    summary.pivot_table(
        index=["group", "model"],
        columns="metric",
        values="value",
    ).round(5).to_string()
)

print("\nSaved:", path)
