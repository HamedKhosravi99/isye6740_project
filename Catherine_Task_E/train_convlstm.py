import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

# Make project root importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.data import load
from src import spatial
from Catherine_Task_E.convlstm import ConvLSTM


def main():
    # Reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    # Require GPU for this Phoenix test
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not available. Run via Slurm on a GPU node."
        )

    device = torch.device("cuda")

    print("Device:", device, flush=True)
    print(
        "GPU:", torch.cuda.get_device_name(0),
        flush=True
    )

    # 6-hour precipitation forecast
    # stride=6 reduces the number of training origins
    print("Loading ERA5 data...", flush=True)
    data = load("train", horizon=6, stride=6)

    # Four examples only for initial testing
    x = torch.as_tensor(
        np.asarray(data["x_seq"][:4]).copy(),
        dtype=torch.float32,
        device=device,
    )

    y = torch.as_tensor(
        np.asarray(data["y_total"][:4]).copy(),
        dtype=torch.float32,
        device=device,
    )

    print("Input shape:", tuple(x.shape))
    print("Target shape:", tuple(y.shape))

    grid_index = spatial.grid_index()

    model = ConvLSTM(
        grid_index=grid_index,
        kernel_size=3,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    # Train for two steps
    for step in range(2):
        model.train()
        optimizer.zero_grad()

        # Model predicts log1p(amount)
        prediction = model(x)

        # Target is transformed to log scale
        target = torch.log1p(
            torch.clamp(y, min=0)
        )

        loss = F.mse_loss(prediction, target)

        loss.backward()
        optimizer.step()

        print(
            f"Step {step + 1}/2 | "
            f"Loss: {loss.item():.6f}",
            flush=True,
        )

    print(
        "ConvLSTM smoke test passed!",
        flush=True,
    )


if __name__ == "__main__":
    main()