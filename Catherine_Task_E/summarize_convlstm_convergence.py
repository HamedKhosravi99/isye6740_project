import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.score import score, compare


def main():
    parser = argparse.ArgumentParser(
        description="Summarize three-seed ConvLSTM convergence results."
    )
    parser.add_argument(
        "--horizon",
        type=int,
        choices=[1, 3, 6, 12, 24],
        default=6,
    )
    args = parser.parse_args()

    horizon = args.horizon
    seeds = [42, 123, 456]

    # Use only the independent 20-epoch prediction files.
    spatial_files = [
        ROOT / f"results/preds/convlstm_k3-e20__H{horizon}__val__s{seed}.parquet"
        for seed in seeds
    ]

    nonspatial_files = [
        ROOT / f"results/preds/convlstm_k1-e20__H{horizon}__val__s{seed}.parquet"
        for seed in seeds
    ]

    for path in spatial_files + nonspatial_files:
        if not path.is_file():
            raise FileNotFoundError(path)

    output_dir = ROOT / "Catherine_Task_E" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"convlstm_3seeds_e20_H{horizon}_val.csv"

    if output_path.exists():
        raise FileExistsError(f"Summary already exists: {output_path}")

    print("=== Spatial ConvLSTM: 20 epochs, 3 seeds ===", flush=True)
    print(score(spatial_files, n_boot=1000, allow_partial=True), flush=True)

    print("\n=== Non-spatial ConvLSTM: 20 epochs, 3 seeds ===", flush=True)
    print(score(nonspatial_files, n_boot=1000, allow_partial=True), flush=True)

    print("\n=== Paired Comparison: Spatial minus Non-spatial ===", flush=True)
    comparison = compare(
        spatial_files,
        nonspatial_files,
        n_boot=1000,
        allow_partial=True,
    )

    print(comparison.to_string(), flush=True)
    comparison.to_csv(output_path)

    print("\nSaved:", output_path, flush=True)


if __name__ == "__main__":
    main()
