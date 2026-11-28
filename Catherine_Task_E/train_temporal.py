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
from Catherine_Task_E.temporal_models import PerCountyLSTM, PerCountyTCN


class PrecipitationDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data["y_total"])

    def __getitem__(self, idx):
        # Load each sample lazily.
        x = np.asarray(
            self.data["x_seq"][idx],
            dtype=np.float32,
        ).copy()

        y = np.asarray(
            self.data["y_total"][idx],
            dtype=np.float32,
        ).copy()

        # Match the target transformation used by existing models.
        y = np.log1p(np.maximum(y, 0.0))

        return torch.from_numpy(x), torch.from_numpy(y)


def make_model(family):
    if family == "lstm":
        return PerCountyLSTM()
    if family == "tcn":
        return PerCountyTCN()
    raise ValueError(f"Unknown family: {family}")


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

        batch_size = x.shape[0]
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
        total_squared_error += ((pred - y) ** 2).sum().item()
        total_values += y.numel()

    return (total_squared_error / total_values) ** 0.5


def main():
    parser = argparse.ArgumentParser(
        description="Train independent per-county temporal baselines."
    )
    parser.add_argument(
        "--family", choices=["lstm", "tcn"], required=True
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--horizon", type=int, choices=[1, 3, 6, 12, 24],
        default=6,
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--stride", type=int, default=6)
    args = parser.parse_args()

    if args.epochs < 1 or args.stride < 1:
        parser.error("Epochs and stride must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint_dir = ROOT / "Catherine_Task_E" / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / (
        f"{args.family}_H{args.horizon}_"
        f"seed{args.seed}_e{args.epochs}_best.pt"
    )

    # Never overwrite an existing experiment.
    if checkpoint_path.exists():
        raise FileExistsError(
            f"Checkpoint already exists: {checkpoint_path}"
        )

    print("=== Temporal Baseline Training ===", flush=True)
    print("Family:", args.family, flush=True)
    print("Seed:", args.seed, flush=True)
    print("Horizon:", args.horizon, flush=True)
    print("Epochs:", args.epochs, flush=True)
    print("Device:", device, flush=True)

    train_data = load(
        "train", horizon=args.horizon, stride=args.stride
    )
    val_data = load(
        "val", horizon=args.horizon, stride=args.stride
    )

    print("Train X:", train_data["x_seq"].shape, flush=True)
    print("Val X:", val_data["x_seq"].shape, flush=True)

    train_loader = DataLoader(
        PrecipitationDataset(train_data),
        batch_size=4,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        PrecipitationDataset(val_data),
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )

    model = make_model(args.family).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters()),
        flush=True,
    )

    best_val_rmse = float("inf")

    for epoch in range(args.epochs):
        print(
            f"Starting epoch {epoch + 1}/{args.epochs}",
            flush=True,
        )

        train_loss = train_one_epoch(
            model, train_loader, optimizer, device
        )
        val_rmse = validate(model, val_loader, device)

        print(
            f"Epoch {epoch + 1}/{args.epochs} "
            f"| Train Loss: {train_loss:.6f} "
            f"| Val Log RMSE: {val_rmse:.6f}",
            flush=True,
        )

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse

            torch.save(
                {
                    "family": args.family,
                    "seed": args.seed,
                    "horizon": args.horizon,
                    "stride": args.stride,
                    "epochs": args.epochs,
                    "epoch": epoch + 1,
                    "val_log_rmse": val_rmse,
                    "model_state_dict": model.state_dict(),
                },
                checkpoint_path,
            )

            print(
                f"Saved best model: {checkpoint_path}",
                flush=True,
            )

    print(
        "Training completed! "
        f"Best Val Log RMSE: {best_val_rmse:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
