import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.score import compare, score


def main():
    parser = argparse.ArgumentParser(
        description="Compare spatial ConvLSTM and U-Net across horizons."
    )
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    horizons = [1, 3, 6, 12, 24]
    seeds = [42, 123, 456]

    output_dir = ROOT / "Catherine_Task_E" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    for horizon in horizons:
        output_path = (
            output_dir
            / f"convlstm_vs_unet_k3_e20_H{horizon}_val.csv"
        )

        if output_path.exists():
            print(f"Loading existing H{horizon}: {output_path}", flush=True)
            comparison = pd.read_csv(output_path, index_col=0)

        else:
            convlstm_files = [
                ROOT
                / f"results/preds/convlstm_k3-e20__H{horizon}__val__s{seed}.parquet"
                for seed in seeds
            ]

            unet_files = [
                ROOT
                / f"results/preds/unet_k3-e20__H{horizon}__val__s{seed}.parquet"
                for seed in seeds
            ]

            for path in convlstm_files + unet_files:
                if not path.is_file():
                    raise FileNotFoundError(path)

            print(f"\n=== H{horizon}: ConvLSTM vs U-Net ===", flush=True)

            print("\nConvLSTM 3x3:", flush=True)
            print(
                score(
                    convlstm_files,
                    n_boot=args.n_boot,
                    allow_partial=True,
                ),
                flush=True,
            )

            print("\nU-Net 3x3:", flush=True)
            print(
                score(
                    unet_files,
                    n_boot=args.n_boot,
                    allow_partial=True,
                ),
                flush=True,
            )

            comparison = compare(
                convlstm_files,
                unet_files,
                n_boot=args.n_boot,
                allow_partial=True,
            )

            print(comparison.to_string(), flush=True)
            comparison.to_csv(output_path)
            print(f"Saved: {output_path}", flush=True)

        rmse = comparison.loc["rmse"]

        summary_rows.append(
            {
                "horizon": horizon,
                "convlstm_rmse": rmse["a"],
                "unet_rmse": rmse["b"],
                "diff": rmse["diff"],
                "ci_low": rmse["ci_low"],
                "ci_high": rmse["ci_high"],
                "p": rmse["p"],
                "convlstm_improvement_pct": (
                    (rmse["b"] - rmse["a"])
                    / rmse["b"]
                    * 100
                ),
            }
        )

    summary_path = (
        output_dir / "convlstm_vs_unet_k3_e20_all_horizons_val.csv"
    )

    if summary_path.exists():
        raise FileExistsError(
            f"Summary already exists: {summary_path}"
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(summary_path, index=False)

    print("\n=== Final cross-model summary ===", flush=True)
    print(summary.to_string(index=False), flush=True)
    print(f"\nSaved: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
