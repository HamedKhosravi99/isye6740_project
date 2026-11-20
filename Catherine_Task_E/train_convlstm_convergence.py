import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load
from src import spatial
from Catherine_Task_E.convlstm import ConvLSTM


class PrecipitationDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data["y_total"])

    def __getitem__(self, idx):
        # Load one sample without materializing the full dataset.
        x = np.asarray(
            self.data["x_seq"][idx],
            dtype=np.float32,
        ).copy()

        y = np.asarray(
            self.data["y_total"][idx],
            dtype=np.float32,
        ).copy()

        # Match the target transformation used for seed 42.
        y = np.log1p(np.maximum(y, 0.0))

        return torch.from_numpy(x), torch.from_numpy(y)


def train_one_epoch(model, loader, optimizer, device):
    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch_idx, (x, y) in enumerate(loader):
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        pred = model(x)
        loss = F.mse_loss(pred, y)

        loss.backward()
        optimizer.step()

        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        if (batch_idx + 1) % 20 == 0:
            print(
                f"Training batch {batch_idx + 1}/{len(loader)} "
                f"| Loss: {loss.item():.6f}",
                flush=True,
            )

    return total_loss / total_samples


@torch.no_grad()
def validate(model, loader, device):
    model.eval()

    total_squared_error = 0.0
    total_values = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        pred = model(x)

        total_squared_error += torch.sum(
            (pred - y) ** 2
        ).item()

        total_values += y.numel()

    return (total_squared_error / total_values) ** 0.5


def main():
    parser = argparse.ArgumentParser(
        description="Train ConvLSTM models with multiple random seeds."
    )

    parser.add_argument(
        "--kernel-size",
        type=int,
        choices=[1, 3],
        default=3,
        help="Use 1 for non-spatial or 3 for spatial ConvLSTM.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )

    parser.add_argument(
        "--horizon",
        type=int,
        default=6,
        help="Forecast horizon in hours.",
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=6,
        help="Temporal sampling stride.",
    )

    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    if args.stride < 1:
        parser.error("--stride must be at least 1")

    seed = args.seed
    kernel_size = args.kernel_size
    epochs = args.epochs
    horizon = args.horizon
    stride = args.stride
    batch_size = 4

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=== ConvLSTM Full Training ===", flush=True)
    print("Seed:", seed, flush=True)
    print("Kernel size:", kernel_size, flush=True)
    print("Horizon:", horizon, flush=True)
    print("Stride:", stride, flush=True)
    print("Epochs:", epochs, flush=True)
    print("Device:", device, flush=True)

    if device.type == "cuda":
        print(
            "GPU:", torch.cuda.get_device_name(0),
            flush=True,
        )

    print("Loading training data...", flush=True)
    train_data = load(
        "train",
        horizon=horizon,
        stride=stride,
    )

    print("Loading validation data...", flush=True)
    val_data = load(
        "val",
        horizon=horizon,
        stride=stride,
    )

    # The shared data loader returns dictionaries.
    print("Train X:", train_data["x_seq"].shape, flush=True)
    print("Train Y:", train_data["y_total"].shape, flush=True)
    print("Val X:", val_data["x_seq"].shape, flush=True)
    print("Val Y:", val_data["y_total"].shape, flush=True)

    train_dataset = PrecipitationDataset(train_data)
    val_dataset = PrecipitationDataset(val_data)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    print("Training samples:", len(train_dataset), flush=True)
    print("Validation samples:", len(val_dataset), flush=True)
    print("Training batches:", len(train_loader), flush=True)
    print("Validation batches:", len(val_loader), flush=True)

    grid_index = spatial.grid_index()

    model = ConvLSTM(
        grid_index=grid_index,
        kernel_size=kernel_size,
    ).to(device)

    print("Model initialized successfully!", flush=True)
    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters()),
        flush=True,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
    )

    best_val_rmse = float("inf")

    checkpoint_dir = ROOT / "Catherine_Task_E" / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Include kernel, horizon, and seed to prevent overwriting other runs.
    checkpoint_path = (
        checkpoint_dir
        / f"convlstm_k{kernel_size}_H{horizon}_seed{seed}_e20_best.pt"
    )

    if checkpoint_path.exists():
        raise FileExistsError(
            f"Checkpoint already exists: {checkpoint_path}. "
            "Move or rename it before retraining this configuration."
        )

    for epoch in range(epochs):
        print(
            f"Starting epoch {epoch + 1}/{epochs}",
            flush=True,
        )

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
        )

        val_rmse = validate(
            model,
            val_loader,
            device,
        )

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Log RMSE: {val_rmse:.6f}",
            flush=True,
        )

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_log_rmse": val_rmse,
                    "kernel_size": kernel_size,
                    "horizon": horizon,
                    "stride": stride,
                    "seed": seed,
                },
                checkpoint_path,
            )

            print(
                f"Saved best model: {checkpoint_path}",
                flush=True,
            )

    print(
        f"Training completed! "
        f"Best Val Log RMSE: {best_val_rmse:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
