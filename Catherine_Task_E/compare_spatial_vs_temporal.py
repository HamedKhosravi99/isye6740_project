import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.score import compare


def main():
    parser = argparse.ArgumentParser(
        description="Compare spatial ConvLSTM with per-county LSTM."
    )
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    horizons = [1, 3, 6, 12, 24]
    seeds = [42, 123, 456]

    output_dir = ROOT / "Catherine_Task_E" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    for horizon in horizons:
        spatial_files = [
            ROOT / (
                f"results/preds/"
                f"convlstm_k3-e20__H{horizon}__val__s{seed}.parquet"
            )
            for seed in seeds
        ]

        temporal_files = [
            ROOT / (
                f"results/preds/"
                f"lstm_e20__H{horizon}__val__s{seed}.parquet"
            )
            for seed in seeds
        ]

        output_path = output_dir / (
            f"convlstm_k3_vs_lstm_e20_H{horizon}_val_3seeds.csv"
        )

        if output_path.exists():
            print(f"Loading existing H{horizon}", flush=True)
            comparison = pd.read_csv(output_path, index_col=0)
        else:
            for path in spatial_files + temporal_files:
                if not path.is_file():
                    raise FileNotFoundError(path)

            print(
                f"\n=== H{horizon}: ConvLSTM 3x3 vs LSTM ===",
                flush=True,
            )

            comparison = compare(
                spatial_files,
                temporal_files,
                n_boot=args.n_boot,
                allow_partial=True,
            )

            print(comparison.to_string(), flush=True)
            comparison.to_csv(output_path)
            print(f"Saved: {output_path}", flush=True)

        rmse = comparison.loc["rmse"]

        summary_rows.append({
            "horizon": horizon,
            "convlstm_rmse": rmse["a"],
            "lstm_rmse": rmse["b"],
            "diff": rmse["diff"],
            "ci_low": rmse["ci_low"],
            "ci_high": rmse["ci_high"],
            "p": rmse["p"],
            "convlstm_improvement_pct": (
                (rmse["b"] - rmse["a"]) / rmse["b"] * 100
            ),
        })

    summary_path = output_dir / (
        "convlstm_k3_vs_lstm_e20_all_horizons_val.csv"
    )

    if summary_path.exists():
        raise FileExistsError(
            f"Summary already exists: {summary_path}"
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(summary_path, index=False)

    print("\n=== Final spatial vs temporal summary ===", flush=True)
    print(summary.to_string(index=False), flush=True)
    print(f"\nSaved: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
