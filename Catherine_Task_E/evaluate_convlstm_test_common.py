import argparse
import sys
from pathlib import Path

import numpy as np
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
        # Load one validation sample without loading the full dataset.
        x = np.asarray(
            self.data["x_seq"][idx],
            dtype=np.float32,
        ).copy()

        return torch.from_numpy(x)


def find_checkpoint(checkpoint_dir, kernel_size, horizon, seed):
    # Prefer the new checkpoint naming convention.
    new_path = (
        checkpoint_dir
        / f"convlstm_k{kernel_size}_H{horizon}_seed{seed}_e20_best.pt"
    )

    if new_path.is_file():
        return new_path

    # Support the original seed-42, horizon-6 checkpoints.
    if seed == 42 and horizon == 6:
        legacy_path = (
            checkpoint_dir / f"convlstm_k{kernel_size}_best.pt"
        )

        if legacy_path.is_file():
            return legacy_path

    raise FileNotFoundError(
        f"No checkpoint found for kernel={kernel_size}, "
        f"horizon={horizon}, seed={seed}"
    )


@torch.inference_mode()
def predict_model(
    checkpoint_path,
    data_loader,
    device,
    kernel_size,
    horizon,
    seed,
):
    # Load the checkpoint using the V100-compatible PyTorch environment.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["kernel_size"] != kernel_size:
        raise ValueError(
            f"Checkpoint kernel mismatch: {checkpoint_path}"
        )

    if checkpoint["horizon"] != horizon:
        raise ValueError(
            f"Checkpoint horizon mismatch: {checkpoint_path}"
        )

    if checkpoint["seed"] != seed:
        raise ValueError(
            f"Checkpoint seed mismatch: {checkpoint_path}"
        )

    model = ConvLSTM(
        grid_index=spatial.grid_index(),
        kernel_size=kernel_size,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    predictions = []

    print(
        f"Loaded checkpoint: {checkpoint_path}",
        flush=True,
    )

    print(
        f"Best epoch: {checkpoint['epoch']}",
        flush=True,
    )

    print(
        f"Checkpoint Val Log RMSE: "
        f"{checkpoint['val_log_rmse']:.6f}",
        flush=True,
    )

    for batch_idx, x in enumerate(data_loader):
        x = x.to(device)

        # Convert log1p model outputs to nonnegative precipitation.
        pred_log = model(x)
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

    predictions = np.concatenate(
        predictions,
        axis=0,
    )

    if not np.isfinite(predictions).all():
        raise ValueError(
            f"Non-finite predictions for kernel {kernel_size}"
        )

    print(
        f"Kernel {kernel_size} prediction shape: "
        f"{predictions.shape}",
        flush=True,
    )

    return predictions


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate ConvLSTM spatial ablations by seed."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--horizon",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--n-boot",
        type=int,
        default=1000,
    )

    args = parser.parse_args()

    if args.stride < 1:
        parser.error("--stride must be at least 1")

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    if args.n_boot < 2:
        parser.error("--n-boot must be at least 2")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=== ConvLSTM Test Common Evaluation ===", flush=True)
    print("Seed:", args.seed, flush=True)
    print("Horizon:", args.horizon, flush=True)
    print("Stride:", args.stride, flush=True)
    print("Device:", device, flush=True)

    # Load the validation rows used for the original experiments.
    val_data = load(
        "test_common",
        horizon=args.horizon,
        stride=args.stride,
    )

    print(
        "Validation X:",
        val_data["x_seq"].shape,
        flush=True,
    )

    print(
        "Validation Y:",
        val_data["y_total"].shape,
        flush=True,
    )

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
        checkpoint_path = find_checkpoint(
            checkpoint_dir=checkpoint_dir,
            kernel_size=kernel_size,
            horizon=args.horizon,
            seed=args.seed,
        )

        print(
            f"\nEvaluating kernel size {kernel_size}...",
            flush=True,
        )

        mu_total = predict_model(
            checkpoint_path=checkpoint_path,
            data_loader=val_loader,
            device=device,
            kernel_size=kernel_size,
            horizon=args.horizon,
            seed=args.seed,
        )

        if mu_total.shape != val_data["y_total"].shape:
            raise ValueError(
                f"Prediction shape mismatch: {mu_total.shape} "
                f"versus {val_data['y_total'].shape}"
            )

        # Save predictions through the shared scorer interface.
        # This model does not output occurrence probabilities.
        # stride=6 covers a subset, so partial validation is enabled.
        prediction_path = save_predictions(
            val_data,
            p_occ=None,
            mu_total=mu_total,
            family="convlstm",
            variant=f"k{kernel_size}-e20",
            split="test_common",
            seed=args.seed,
            allow_partial=False,
        )

        prediction_paths[kernel_size] = prediction_path

        print(
            "Saved predictions:",
            prediction_path,
            flush=True,
        )

    print("\n=== Shared Scorer Results ===", flush=True)

    for kernel_size in [3, 1]:
        result = score(
            prediction_paths[kernel_size],
            n_boot=args.n_boot,
            allow_partial=False,
        )

        print(
            f"\nKernel {kernel_size} score:",
            flush=True,
        )

        print(result, flush=True)

    print(
        "\n=== Paired Comparison: 3x3 minus 1x1 ===",
        flush=True,
    )

    comparison = compare(
        prediction_paths[3],
        prediction_paths[1],
        n_boot=args.n_boot,
        allow_partial=False,
    )

    print(comparison.to_string(), flush=True)

    output_dir = ROOT / "Catherine_Task_E" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Include the seed to avoid overwriting prior comparison files.
    comparison_path = (
        output_dir
        / f"convlstm_k3_vs_k1_H{args.horizon}_test_common_seed{args.seed}.csv"
    )

    if comparison_path.exists():
        raise FileExistsError(
            f"Comparison file already exists: {comparison_path}"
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
