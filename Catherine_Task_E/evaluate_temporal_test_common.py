import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load
from src.score import save_predictions, score, compare
from Catherine_Task_E.temporal_models import (
    PerCountyLSTM,
    PerCountyTCN,
)


class ValidationDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data["y_total"])

    def __getitem__(self, idx):
        # Read one sample lazily without loading the full dataset.
        x = np.asarray(
            self.data["x_seq"][idx],
            dtype=np.float32,
        ).copy()

        return torch.from_numpy(x)


def make_model(family):
    if family == "lstm":
        return PerCountyLSTM()

    if family == "tcn":
        return PerCountyTCN()

    raise ValueError(f"Unknown model family: {family}")


@torch.inference_mode()
def predict_model(
    family,
    checkpoint_path,
    data_loader,
    device,
    horizon,
    seed,
):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    # Verify that the checkpoint matches the requested experiment.
    if checkpoint["family"] != family:
        raise ValueError("Checkpoint family mismatch")

    if checkpoint["horizon"] != horizon:
        raise ValueError("Checkpoint horizon mismatch")

    if checkpoint["seed"] != seed:
        raise ValueError("Checkpoint seed mismatch")

    model = make_model(family).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"\nLoaded checkpoint: {checkpoint_path}", flush=True)
    print(f"Best epoch: {checkpoint['epoch']}", flush=True)
    print(
        f"Checkpoint Val Log RMSE: "
        f"{checkpoint['val_log_rmse']:.6f}",
        flush=True,
    )

    predictions = []

    for batch_idx, x in enumerate(data_loader):
        x = x.to(device)

        # Convert log1p predictions back to nonnegative millimeters.
        pred_log = model(x)
        pred_mm = torch.expm1(pred_log).clamp(min=0.0)

        predictions.append(pred_mm.cpu().numpy())

        if (batch_idx + 1) % 20 == 0:
            print(
                f"{family}: batch {batch_idx + 1}/"
                f"{len(data_loader)}",
                flush=True,
            )

    predictions = np.concatenate(predictions, axis=0)

    if not np.isfinite(predictions).all():
        raise ValueError(f"Non-finite predictions: {family}")

    print(
        f"{family} prediction shape: {predictions.shape}",
        flush=True,
    )

    return predictions


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate per-county LSTM and TCN baselines."
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--horizon",
        type=int,
        choices=[1, 3, 6, 12, 24],
        default=6,
    )
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--n-boot", type=int, default=1000)

    args = parser.parse_args()

    if args.stride < 1:
        parser.error("--stride must be positive")

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    if args.n_boot < 2:
        parser.error("--n-boot must be at least 2")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint_dir = ROOT / "Catherine_Task_E" / "checkpoints"
    output_dir = ROOT / "Catherine_Task_E" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    families = ["lstm", "tcn"]

    checkpoint_paths = {
        family: checkpoint_dir / (
            f"{family}_H{args.horizon}_"
            f"seed{args.seed}_e20_best.pt"
        )
        for family in families
    }

    comparison_path = output_dir / (
        f"lstm_e20_vs_tcn_e20_"
        f"H{args.horizon}_test_common_seed{args.seed}.csv"
    )

    # Check required inputs and existing outputs before running.
    for path in checkpoint_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    if comparison_path.exists():
        raise FileExistsError(
            f"Comparison already exists: {comparison_path}"
        )

    for family in families:
        prediction_path = ROOT / "results" / "preds" / (
            f"{family}_e20__H{args.horizon}__test_common__s{args.seed}.parquet"
        )
        if prediction_path.exists():
            raise FileExistsError(
                f"Prediction already exists: {prediction_path}"
            )

    print("=== Temporal Test Common Evaluation ===", flush=True)
    print("Seed:", args.seed, flush=True)
    print("Horizon:", args.horizon, flush=True)
    print("Stride:", args.stride, flush=True)
    print("Device:", device, flush=True)

    val_data = load(
        "test_common",
        horizon=args.horizon,
        stride=args.stride,
    )

    print("Validation X:", val_data["x_seq"].shape, flush=True)
    print("Validation Y:", val_data["y_total"].shape, flush=True)

    loader = DataLoader(
        ValidationDataset(val_data),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    prediction_paths = {}

    for family in families:
        print(f"\nEvaluating {family.upper()}...", flush=True)

        mu_total = predict_model(
            family=family,
            checkpoint_path=checkpoint_paths[family],
            data_loader=loader,
            device=device,
            horizon=args.horizon,
            seed=args.seed,
        )

        if mu_total.shape != val_data["y_total"].shape:
            raise ValueError(
                f"Prediction shape mismatch for {family}: "
                f"{mu_total.shape} vs {val_data['y_total'].shape}"
            )

        prediction_path = save_predictions(
            val_data,
            p_occ=None,
            mu_total=mu_total,
            family=family,
            variant="e20",
            split="test_common",
            seed=args.seed,
            allow_partial=False,
        )

        prediction_paths[family] = prediction_path

        print(
            f"Saved predictions: {prediction_path}",
            flush=True,
        )

    print("\n=== Shared Scorer Results ===", flush=True)

    for family in families:
        print(f"\n{family.upper()} score:", flush=True)
        result = score(
            prediction_paths[family],
            n_boot=args.n_boot,
            allow_partial=False,
        )
        print(result, flush=True)

    print("\n=== Paired Comparison: LSTM minus TCN ===", flush=True)

    comparison = compare(
        prediction_paths["lstm"],
        prediction_paths["tcn"],
        n_boot=args.n_boot,
        allow_partial=False,
    )

    print(comparison.to_string(), flush=True)

    comparison.to_csv(comparison_path)

    print(f"\nSaved comparison: {comparison_path}", flush=True)
    print("\nEvaluation completed!", flush=True)


if __name__ == "__main__":
    main()
