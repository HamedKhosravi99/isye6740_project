import sys
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.score import score, compare

parser = argparse.ArgumentParser()
parser.add_argument("--horizon", type=int, choices=[1, 3, 6, 12, 24], default=6)
args = parser.parse_args()

horizon = args.horizon
seeds = [42, 123, 456]

spatial_files = [
    ROOT / f"results/preds/convlstm_k3__H{horizon}__val__s{seed}.parquet"
    for seed in seeds
]

nonspatial_files = [
    ROOT / f"results/preds/convlstm_k1__H{horizon}__val__s{seed}.parquet"
    for seed in seeds
]

for path in spatial_files + nonspatial_files:
    if not path.is_file():
        raise FileNotFoundError(path)

print("=== Spatial ConvLSTM: 3 seeds ===", flush=True)

spatial_result = score(
    spatial_files,
    n_boot=1000,
    allow_partial=True,
)

print(spatial_result, flush=True)

print("\n=== Non-spatial ConvLSTM: 3 seeds ===", flush=True)

nonspatial_result = score(
    nonspatial_files,
    n_boot=1000,
    allow_partial=True,
)

print(nonspatial_result, flush=True)

print("\n=== Paired Comparison: 3x3 minus 1x1 ===", flush=True)

comparison = compare(
    spatial_files,
    nonspatial_files,
    n_boot=1000,
    allow_partial=True,
)

print(comparison.to_string(), flush=True)

output_dir = ROOT / "Catherine_Task_E" / "evaluation"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / f"convlstm_3seeds_H{horizon}_val.csv"
comparison.to_csv(output_path)

print("\nSaved:", output_path, flush=True)
