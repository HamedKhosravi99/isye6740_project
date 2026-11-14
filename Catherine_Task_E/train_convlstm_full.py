import sys
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load
from src import spatial
from Catherine_Task_E.convlstm import ConvLSTM

class PrecipitationDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data.y_total)

    def __getitem__(self, idx):
        # Read one sample at a time to avoid loading the full dataset.
        x = np.asarray(self.data.x_seq[idx], dtype=np.float32)
        y = np.asarray(self.data.y_total[idx], dtype=np.float32)

        # Predict precipitation in log1p space.
        y = np.log1p(np.maximum(y, 0.0))

        return torch.from_numpy(x), torch.from_numpy(y)

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_samples = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        pred = model(x)
        loss = torch.nn.functional.mse_loss(pred, y)
        loss.backward()
        optimizer.step()

        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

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
        total_squared_error += torch.sum((pred - y) ** 2).item()
        total_values += y.numel()

    return (total_squared_error / total_values) ** 0.5

def main():
    print("=== ConvLSTM Full Training ===")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    print("Loading training data...")
    train_data = load("train", horizon=6, stride=6)

    print("Loading validation data...")
    val_data = load("val", horizon=6, stride=6)

    print("Train X:", train_data.x_seq.shape)
    print("Train Y:", train_data.y_total.shape)
    print("Val X:", val_data.x_seq.shape)
    print("Val Y:", val_data.y_total.shape)

    # Create data loaders.
    train_dataset = PrecipitationDataset(train_data)
    val_dataset = PrecipitationDataset(val_data)

    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Training batches:", len(train_loader))

    grid_index = spatial.grid_index()
    model = ConvLSTM(
        grid_index=grid_index,
        kernel_size=3,
    ).to(device)

    print("Model initialized successfully!")
    print("Parameters:", sum(p.numel() for p in model.parameters()))

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    epochs = 5
    best_val_rmse = float("inf")

    checkpoint_dir = ROOT / "Catherine_Task_E" / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device
        )

        val_rmse = validate(model, val_loader, device)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Log RMSE: {val_rmse:.4f}",
            flush=True,
        )

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse

            checkpoint_path = (
                checkpoint_dir / "convlstm_k3_best.pt"
            )

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_log_rmse": val_rmse,
                    "kernel_size": 3,
                    "horizon": 6,
                },
                checkpoint_path,
            )

            print(
                f"Saved best model: {checkpoint_path}",
                flush=True,
            )


if __name__ == "__main__":
    main()