import argparse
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

        # Clip negative precipitation and use log1p targets.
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
        description="Train spatial and non-spatial ConvLSTM models."
    )

    parser.add_argument(
        "--kernel-size",
        type=int,
        choices=[1, 3],
        default=3,
        help="Convolution kernel size: 1 (non-spatial) or 3 (spatial).",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs.",
    )

    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    horizon = 6
    kernel_size = args.kernel_size
    batch_size = 4
    epochs = args.epochs

    print("=== ConvLSTM Full Training ===", flush=True)
    print("Kernel size:", kernel_size, flush=True)
    print("Epochs:", epochs, flush=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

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
        stride=6,
    )

    print("Loading validation data...", flush=True)
    val_data = load(
        "val",
        horizon=horizon,
        stride=6,
    )

    # The shared data loader returns dictionaries.
    print("Train X:", train_data["x_seq"].shape)
    print("Train Y:", train_data["y_total"].shape)
    print("Val X:", val_data["x_seq"].shape)
    print("Val Y:", val_data["y_total"].shape)

    # Create datasets and batch loaders.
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

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    # Initialize the ConvLSTM model.
    grid_index = spatial.grid_index()

    model = ConvLSTM(
        grid_index=grid_index,
        kernel_size=kernel_size,
    ).to(device)

    print("Model initialized successfully!")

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

    checkpoint_dir = (
        ROOT / "Catherine_Task_E" / "checkpoints"
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = (
        checkpoint_dir / f"convlstm_k{kernel_size}_best.pt"
    )

    # Train and save the best validation checkpoint.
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
                    "seed": 42,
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