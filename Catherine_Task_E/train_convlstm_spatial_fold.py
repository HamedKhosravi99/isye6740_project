"""Leakage-controlled ConvLSTM training for spatial hold-out."""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load, fold
from src import spatial
from Catherine_Task_E.convlstm import ConvLSTM


class RainDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data["y_total"])

    def __getitem__(self, i):
        x = np.asarray(
            self.data["x_seq"][i], dtype=np.float32
        ).copy()

        y = np.asarray(
            self.data["y_total"][i], dtype=np.float32
        ).copy()

        y = np.log1p(np.maximum(y, 0.0))

        return (
            torch.from_numpy(x),
            torch.from_numpy(y),
        )


def masked_mse(pred, target, county_idx):
    """Compute loss only on supervised training counties."""
    return F.mse_loss(
        pred.index_select(1, county_idx),
        target.index_select(1, county_idx),
    )


def train_epoch(
    model, loader, optimizer, device,
    county_idx, max_batches,
):
    model.train()
    total = 0.0
    n = 0

    for batch_no, (x, y) in enumerate(loader, start=1):
        if max_batches and batch_no > max_batches:
            break

        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)

        pred = model(x)

        loss = masked_mse(pred, y, county_idx)

        if not torch.isfinite(loss):
            raise FloatingPointError(
                "Non-finite training loss"
            )

        loss.backward()
        optimizer.step()

        total += float(loss.item()) * len(x)
        n += len(x)

        if batch_no % 50 == 0:
            print(
                f"Training batch {batch_no}: "
                f"masked MSE={loss.item():.6f}",
                flush=True,
            )

    return total / max(n, 1)


@torch.no_grad()
def validate(model, loader, device, county_idx):
    """Early stopping uses validation training counties only."""
    model.eval()

    sum_squared = 0.0
    n_values = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        pred = model(x)

        error = (
            pred.index_select(1, county_idx)
            - y.index_select(1, county_idx)
        )

        sum_squared += float((error ** 2).sum().item())
        n_values += error.numel()

    if n_values == 0:
        raise RuntimeError("Empty validation partition")

    return (sum_squared / n_values) ** 0.5


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fold", type=int, choices=range(5), required=True
    )
    parser.add_argument(
        "--kernel-size", type=int,
        choices=[1, 3], required=True
    )
    parser.add_argument(
        "--horizon", type=int, default=6
    )
    parser.add_argument(
        "--seed", type=int, default=42
    )
    parser.add_argument(
        "--epochs", type=int, default=20
    )
    parser.add_argument(
        "--stride", type=int, default=6
    )
    parser.add_argument(
        "--batch-size", type=int, default=4
    )
    parser.add_argument(
        "--max-train-batches", type=int, default=0,
        help="Limit batches for a smoke test; 0 means all."
    )
    parser.add_argument(
        "--smoke", action="store_true",
        help="Keep smoke checkpoints separate from full runs."
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")

    if args.max_train_batches < 0:
        parser.error("max-train-batches cannot be negative")

    if args.max_train_batches and not args.smoke:
        parser.error(
            "Limited-batch experiments must use --smoke"
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    info = fold(args.fold)

    train_idx = np.asarray(
        info["train"], dtype=np.int64
    )
    test_idx = np.asarray(
        info["test"], dtype=np.int64
    )
    buffer_idx = np.asarray(
        info["buffer"], dtype=np.int64
    )

    # Verify that the spatial partitions do not overlap.
    train_set = set(train_idx.tolist())
    test_set = set(test_idx.tolist())
    buffer_set = set(buffer_idx.tolist())

    assert not train_set & test_set
    assert not train_set & buffer_set
    assert not test_set & buffer_set

    assert (
        len(train_set)
        + len(test_set)
        + len(buffer_set)
        == 159
    )

    print("=== ConvLSTM Spatial Hold-out ===", flush=True)
    print("Fold:", args.fold, flush=True)
    print("Kernel:", args.kernel_size, flush=True)
    print("Seed:", args.seed, flush=True)
    print("Device:", device, flush=True)
    print("Training counties:", len(train_idx), flush=True)
    print("Held-out counties:", len(test_idx), flush=True)
    print("Buffer counties:", len(buffer_idx), flush=True)
    print("Training county indices:", train_idx.tolist(), flush=True)

    if device.type == "cuda":
        print(
            "GPU:", torch.cuda.get_device_name(0),
            flush=True,
        )

    train_data = load(
        "train",
        horizon=args.horizon,
        stride=args.stride,
        fold=args.fold,
        climatology=False,
    )

    val_data = load(
        "val",
        horizon=args.horizon,
        stride=args.stride,
        fold=args.fold,
        climatology=False,
    )

    for name, data in [
        ("train", train_data),
        ("val", val_data),
    ]:
        assert data["y_total"].shape[1] == 159
        assert data["x_seq"].shape[1:] == (
            159, 72, 8
        )

        print(
            name,
            "X:", data["x_seq"].shape,
            "Y:", data["y_total"].shape,
            flush=True,
        )

    # Only these county columns contribute to supervised loss.
    county_idx = torch.tensor(
        train_idx, dtype=torch.long, device=device
    )

    train_loader = DataLoader(
        RainDataset(train_data),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        RainDataset(val_data),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = ConvLSTM(
        grid_index=spatial.grid_index(),
        kernel_size=args.kernel_size,
    ).to(device)

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    print("Parameters:", parameter_count, flush=True)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=1e-3
    )

    checkpoint_dir = (
        ROOT / "Catherine_Task_E/checkpoints/spatial_holdout"
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    run_name = (
        f"convlstm_k{args.kernel_size}"
        f"_H{args.horizon}"
        f"_fold{args.fold}"
        f"_seed{args.seed}"
        f"_{'smoke' if args.smoke else 'e' + str(args.epochs)}"
    )

    checkpoint_path = (
        checkpoint_dir / f"{run_name}_best.pt"
    )

    if checkpoint_path.exists():
        raise FileExistsError(
            f"Checkpoint already exists: {checkpoint_path}"
        )

    best_val = float("inf")
    best_epoch = None

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            county_idx,
            args.max_train_batches,
        )

        val_rmse = validate(
            model,
            val_loader,
            device,
            county_idx,
        )

        print(
            f"Epoch {epoch}/{args.epochs} "
            f"| Train masked MSE: {train_loss:.6f} "
            f"| Val train-county log RMSE: {val_rmse:.6f}",
            flush=True,
        )

        if val_rmse < best_val:
            best_val = val_rmse
            best_epoch = epoch

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "kernel_size": args.kernel_size,
                    "horizon": args.horizon,
                    "stride": args.stride,
                    "fold": args.fold,
                    "seed": args.seed,
                    "epoch": epoch,
                    "epochs_requested": args.epochs,
                    "best_val_log_rmse": best_val,
                    "train_county_idx": train_idx,
                    "test_county_idx": test_idx,
                    "buffer_county_idx": buffer_idx,
                    "parameter_count": parameter_count,
                    "smoke": args.smoke,
                },
                checkpoint_path,
            )

    print(
        "Best epoch:", best_epoch,
        "| Best train-county Val Log RMSE:",
        best_val,
        flush=True,
    )
    print("Saved:", checkpoint_path, flush=True)


if __name__ == "__main__":
    main()
