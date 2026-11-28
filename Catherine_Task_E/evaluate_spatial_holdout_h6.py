"""Evaluate five-fold spatial hold-out on frozen 2022 test_common data."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load, fold
from src import spatial
from src.score import score, compare
from Catherine_Task_E.convlstm import ConvLSTM


HORIZON = 6
SEED = 42
EPOCHS = 20
FOLDS = range(5)
KERNELS = (3, 1)
BATCH_SIZE = 4

CKPT_DIR = (
    ROOT / "Catherine_Task_E/checkpoints/spatial_holdout"
)
PRED_DIR = ROOT / "results/preds"
EVAL_DIR = ROOT / "Catherine_Task_E/evaluation"

PRED_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)


class InputDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data["y_total"])

    def __getitem__(self, i):
        x = np.asarray(
            self.data["x_seq"][i],
            dtype=np.float32,
        ).copy()
        return torch.from_numpy(x)


def checkpoint_path(k, kernel):
    return CKPT_DIR / (
        f"convlstm_k{kernel}_H{HORIZON}"
        f"_fold{k}_seed{SEED}_e{EPOCHS}_best.pt"
    )


def load_model(k, kernel, info, device):
    path = checkpoint_path(k, kernel)

    if not path.is_file():
        raise FileNotFoundError(path)

    # These files were created locally by our own training script.
    # Never use weights_only=False with untrusted checkpoint files.
    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    expected = {
        "fold": k,
        "kernel_size": kernel,
        "horizon": HORIZON,
        "seed": SEED,
        "smoke": False,
        "epochs_requested": EPOCHS,
    }

    for key, value in expected.items():
        if ckpt.get(key) != value:
            raise ValueError(
                f"{path}: {key} mismatch; "
                f"expected {value}, got {ckpt.get(key)}"
            )

    for key, partition in (
        ("train_county_idx", "train"),
        ("test_county_idx", "test"),
        ("buffer_county_idx", "buffer"),
    ):
        saved = np.sort(
            np.asarray(ckpt[key], dtype=np.int64)
        )
        current = np.sort(
            np.asarray(info[partition], dtype=np.int64)
        )
        if not np.array_equal(saved, current):
            raise ValueError(
                f"{path}: saved {partition} indices mismatch"
            )

    model = ConvLSTM(
        grid_index=spatial.grid_index(),
        kernel_size=kernel,
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(
        f"Loaded fold={k}, k={kernel}, "
        f"best epoch={ckpt['epoch']}, "
        f"parameters={ckpt['parameter_count']}",
        flush=True,
    )

    return model


@torch.inference_mode()
def predict(model, loader, device):
    outputs = []

    for batch_no, x in enumerate(loader, start=1):
        x = x.to(device)

        pred_log = model(x)
        pred_mm = torch.expm1(pred_log).clamp(min=0.0)

        outputs.append(
            pred_mm.cpu().numpy().astype(np.float32)
        )

        if batch_no % 100 == 0:
            print(
                f"  Inference batch {batch_no}/{len(loader)}",
                flush=True,
            )

    result = np.concatenate(outputs, axis=0)

    if not np.isfinite(result).all():
        raise ValueError("Non-finite rainfall predictions")

    return result


def make_frame(data, predicted, heldout):
    n_origins, n_counties = data["y_total"].shape

    if predicted.shape != (n_origins, n_counties):
        raise ValueError(
            f"Incorrect prediction shape: {predicted.shape}"
        )

    if len(data["origin_time"]) != n_origins:
        raise ValueError("Origin time length mismatch")

    ids = np.asarray(data["county_id"])[heldout]

    rain = np.asarray(
        data["y_total"], dtype=np.float32
    )[:, heldout]

    occurrence = np.asarray(
        data["y_occ"], dtype=np.int8
    )[:, heldout]

    amount = predicted[:, heldout]

    # Only a deterministic occurrence indicator is available.
    # It is NOT a calibrated occurrence probability.
    threshold = float(data["threshold_mm"])
    deterministic_occ = (
        amount > threshold
    ).astype(np.float32)

    frame = pd.DataFrame({
        "origin_time": np.repeat(
            np.asarray(data["origin_time"]),
            len(heldout),
        ),
        "county_id": np.tile(ids, n_origins),
        "p_occ": deterministic_occ.ravel(),
        "mu_total": amount.ravel(),
        "y_total": rain.ravel(),
        "y_occ": occurrence.ravel(),
    })

    return frame


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=== Spatial Hold-out: 2022 Test Common ===")
    print("Device:", device)
    print("Horizon:", HORIZON)
    print("Seed:", SEED)

    # Every county must appear in exactly one held-out fold.
    test_groups = [
        np.asarray(fold(k)["test"], dtype=np.int64)
        for k in FOLDS
    ]

    all_heldout = np.concatenate(test_groups)

    if not np.array_equal(
        np.sort(all_heldout),
        np.arange(159),
    ):
        raise ValueError(
            "Held-out folds must partition all 159 counties"
        )

    frames = {kernel: [] for kernel in KERNELS}
    reference_times = None
    reference_ids = None

    for k in FOLDS:
        info = fold(k)
        heldout = np.sort(
            np.asarray(info["test"], dtype=np.int64)
        )

        print(
            f"\n=== Fold {k}: {len(heldout)} held-out counties ===",
            flush=True,
        )

        # Fold-specific scalers; full weather inputs remain available.
        data = load(
            "test_common",
            horizon=HORIZON,
            stride=6,
            fold=k,
            climatology=False,
        )

        times = np.asarray(data["origin_time"])
        ids = np.asarray(data["county_id"])

        if reference_times is None:
            reference_times = times.copy()
            reference_ids = ids.copy()
        elif not (
            np.array_equal(times, reference_times)
            and np.array_equal(ids, reference_ids)
        ):
            raise ValueError(
                "Different test origins or county order across folds"
            )

        loader = DataLoader(
            InputDataset(data),
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        )

        for kernel in KERNELS:
            print(
                f"\nPredicting fold={k}, kernel={kernel}",
                flush=True,
            )

            model = load_model(
                k, kernel, info, device
            )

            prediction = predict(
                model, loader, device
            )

            fold_frame = make_frame(
                data, prediction, heldout
            )

            frames[kernel].append(fold_frame)

            error = (
                fold_frame["mu_total"].to_numpy()
                - fold_frame["y_total"].to_numpy()
            )

            print(
                "Fold pooled RMSE (diagnostic only):",
                float(np.sqrt(np.mean(error ** 2))),
                flush=True,
            )

            del model

        if device.type == "cuda":
            torch.cuda.empty_cache()

    paths = {}
    merged = {}

    for kernel in KERNELS:
        result = pd.concat(
            frames[kernel], ignore_index=True
        ).sort_values(
            ["origin_time", "county_id"]
        ).reset_index(drop=True)

        expected_rows = len(reference_times) * 159

        if len(result) != expected_rows:
            raise ValueError(
                f"Kernel {kernel}: expected "
                f"{expected_rows} rows, got {len(result)}"
            )

        if result.duplicated(
            ["origin_time", "county_id"]
        ).any():
            raise ValueError(
                f"Kernel {kernel}: duplicated origin/county rows"
            )

        if result["county_id"].nunique() != 159:
            raise ValueError(
                f"Kernel {kernel}: missing held-out counties"
            )

        path = PRED_DIR / (
            f"convlstm_spatialholdout-k{kernel}-e20"
            f"__H6__test_common__s42.parquet"
        )

        result.to_parquet(path, index=False)

        paths[kernel] = path
        merged[kernel] = result

        print(
            f"\nSaved k{kernel}: {path}, "
            f"rows={len(result)}",
            flush=True,
        )

    # Check identical ground truth and row ordering.
    for col in (
        "origin_time", "county_id", "y_total", "y_occ"
    ):
        if not np.array_equal(
            merged[3][col].to_numpy(),
            merged[1][col].to_numpy(),
        ):
            raise ValueError(
                f"Spatial and no-space truth mismatch: {col}"
            )

    print("\n=== Held-out model scores ===")

    for kernel in KERNELS:
        print(f"\nConvLSTM kernel={kernel}", flush=True)

        result = score(
            paths[kernel],
            horizon=HORIZON,
            split="test_common",
            n_boot=1000,
            allow_partial=True,
        )

        print(result, flush=True)

    print("\n=== Paired 3x3 minus 1x1 ===")

    comparison = compare(
        paths[3],
        paths[1],
        horizon=HORIZON,
        split="test_common",
        n_boot=1000,
        allow_partial=True,
    )

    print(comparison.to_string(), flush=True)

    csv_path = (
        EVAL_DIR
        / "convlstm_spatialholdout_k3_vs_k1_H6_test_common.csv"
    )
    comparison.to_csv(csv_path)

    rmse = comparison.loc["rmse"]

    print("\n=== FINAL SPATIAL HOLD-OUT RMSE ===")
    print("3x3:", rmse["a"])
    print("1x1:", rmse["b"])
    print("Difference (3x3 - 1x1):", rmse["diff"])
    print("95% CI:", rmse["ci_low"], rmse["ci_high"])
    print("p-value:", rmse["p"])
    print("Saved comparison:", csv_path)

    print(
        "\nNote: p_occ is a deterministic thresholded forecast, "
        "not a calibrated probability. Interpret the RMSE "
        "comparison as the primary result, not Brier/AUROC/AUPRC."
    )


if __name__ == "__main__":
    main()
