import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load
from src import spatial
from src.score import save_predictions, score, compare
from Catherine_Task_E.convlstm import ConvLSTM


class ValidationDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data["y_total"])

    def __getitem__(self, idx):
        # Load one validation sample without copying the full dataset.
        x = np.asarray(
            self.data["x_seq"][idx],
            dtype=np.float32,
        ).copy()

        return torch.from_numpy(x)


@torch.inference_mode()
def predict_model(checkpoint_path, data_loader, device, kernel_size):
    # Restore the best checkpoint for the requested kernel size.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["kernel_size"] != kernel_size:
        raise ValueError(
            f"Checkpoint kernel size does not match: {checkpoint_path}"
        )

    model = ConvLSTM(
        grid_index=spatial.grid_index(),
        kernel_size=kernel_size,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    predictions = []

    for batch_idx, x in enumerate(data_loader):
        x = x.to(device)

        # Model outputs are in log1p precipitation space.
        pred_log = model(x)

        # Convert predicted precipitation back to millimeters.
        pred_mm = torch.expm1(pred_log).clamp(min=0.0)

        predictions.append(
            pred_mm.cpu().numpy()
        )

        if (batch_idx + 1) % 20 == 0:
            print(
                f"Kernel {kernel_size}: "
                f"batch {batch_idx + 1}/{len(data_loader)}",
                flush=True,
            )

    predictions = np.concatenate(predictions, axis=0)

    if not np.isfinite(predictions).all():
        raise ValueError(
            f"Non-finite predictions detected for kernel {kernel_size}"
        )

    print(
        f"Kernel {kernel_size} prediction shape:",
        predictions.shape,
        flush=True,
    )

    print(
        f"Kernel {kernel_size} best checkpoint epoch:",
        checkpoint["epoch"],
        flush=True,
    )

    return predictions


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate spatial and non-spatial ConvLSTM models."
    )

    parser.add_argument(
        "--horizon",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--n-boot",
        type=int,
        default=1000,
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=== ConvLSTM Validation Evaluation ===", flush=True)
    print("Device:", device, flush=True)
    print("Horizon:", args.horizon, flush=True)
    print("Stride:", args.stride, flush=True)

    # Load the same validation subset used during training.
    val_data = load(
        "val",
        horizon=args.horizon,
        stride=args.stride,
    )

    print("Validation X:", val_data["x_seq"].shape, flush=True)
    print("Validation Y:", val_data["y_total"].shape, flush=True)

    val_dataset = ValidationDataset(val_data)

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    checkpoint_dir = ROOT / "Catherine_Task_E" / "checkpoints"

    prediction_paths = {}

    for kernel_size in [3, 1]:
        checkpoint_path = (
            checkpoint_dir / f"convlstm_k{kernel_size}_best.pt"
        )

        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)

        print(
            f"\nEvaluating kernel size {kernel_size}...",
            flush=True,
        )

        mu_total = predict_model(
            checkpoint_path=checkpoint_path,
            data_loader=val_loader,
            device=device,
            kernel_size=kernel_size,
        )

        if mu_total.shape != val_data["y_total"].shape:
            raise ValueError(
                f"Prediction shape {mu_total.shape} does not match "
                f"target shape {val_data['y_total'].shape}"
            )

        # Save amount predictions in the shared scorer format.
        # Occurrence probabilities are unavailable for this model.
        # Stride=6 covers only a subset of validation origins.
        prediction_path = save_predictions(
            val_data,
            p_occ=None,
            mu_total=mu_total,
            family="convlstm",
            variant=f"k{kernel_size}",
            split="val",
            seed=args.seed,
            allow_partial=True,
        )

        prediction_paths[kernel_size] = prediction_path

        print(
            "Saved predictions:",
            prediction_path,
            flush=True,
        )

    print("\n=== Shared Scorer Results ===", flush=True)

    for kernel_size in [3, 1]:
        print(
            f"\nKernel {kernel_size} score:",
            flush=True,
        )

        result = score(
            prediction_paths[kernel_size],
            n_boot=args.n_boot,
            allow_partial=True,
        )

        print(result, flush=True)

    print("\n=== Paired Comparison: 3x3 minus 1x1 ===", flush=True)

    comparison = compare(
        prediction_paths[3],
        prediction_paths[1],
        n_boot=args.n_boot,
        allow_partial=True,
    )

    print(comparison.to_string(), flush=True)

    output_dir = ROOT / "Catherine_Task_E" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison_path = (
        output_dir / f"convlstm_k3_vs_k1_H{args.horizon}_val.csv"
    )

    comparison.to_csv(comparison_path)

    print(
        "\nSaved comparison:",
        comparison_path,
        flush=True,
    )

    print("\nEvaluation completed!", flush=True)


if __name__ == "__main__":
    main()