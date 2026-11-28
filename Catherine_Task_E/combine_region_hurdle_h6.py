"""Combine region-level Bayesian wet and Gamma posteriors on H6 validation."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, gammaincc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load
from Catherine_Task_E.diagnose_numpyro_bym_wet import (
    extract_features as extract_wet,
    load_graph,
    reconstruct_effect,
)
from Catherine_Task_E.diagnose_numpyro_gamma import (
    extract_features as extract_gamma,
)

CKPT = ROOT / "Catherine_Task_E/checkpoints"
PRED = ROOT / "results/preds"
PRED.mkdir(parents=True, exist_ok=True)


def read_npz(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with np.load(path) as file:
        return {key: file[key].copy() for key in file.files}


def check_counties(samples, county_ids):
    if not np.array_equal(samples["county_id"], county_ids):
        raise ValueError("Checkpoint county order does not match data")


def standardized_features(raw, samples):
    sd = np.asarray(samples["feature_sd"])
    if np.any(sd <= 0):
        raise ValueError("Invalid saved feature standard deviation")

    return (
        (raw - samples["feature_mean"]) / sd
    ).astype(np.float64)


def total_county_effect(sample, region_idx, spatial, eigval, eigvec):
    county_effect = reconstruct_effect(
        sample, spatial, eigval, eigvec
    )

    z_region = np.asarray(sample["z_region"])
    sigma_region = float(sample["sigma_region"])

    region_effect = sigma_region * (
        z_region - z_region.mean()
    )

    return county_effect + region_effect[region_idx]


def predict_wet(x, samples, spatial, eigval, eigvec):
    region_idx = samples["region_idx"].astype(int)
    n_draws = len(samples["intercept"])
    result = np.zeros(x.shape[:2], dtype=np.float64)

    for i in range(n_draws):
        sample = {
            key: values[i]
            for key, values in samples.items()
            if key not in {
                "feature_mean",
                "feature_sd",
                "county_id",
                "region_idx",
            }
        }

        effects = total_county_effect(
            sample, region_idx, spatial, eigval, eigvec
        )

        logits = (
            float(sample["intercept"])
            + np.einsum(
                "tcp,p->tc", x, sample["beta"],
                optimize=True,
            )
            + effects[None, :]
        )

        result += expit(logits) / n_draws

    return result


def predict_gamma(x, samples, spatial, eigval, eigvec):
    region_idx = samples["region_idx"].astype(int)
    n_draws = len(samples["intercept"])

    positive_mean = np.zeros(
        x.shape[:2], dtype=np.float64
    )
    survival = np.zeros(
        x.shape[:2], dtype=np.float64
    )

    for i in range(n_draws):
        sample = {
            key: values[i]
            for key, values in samples.items()
            if key not in {
                "feature_mean",
                "feature_sd",
                "county_id",
                "region_idx",
            }
        }

        effects = total_county_effect(
            sample, region_idx, spatial, eigval, eigvec
        )

        log_mean = (
            float(sample["intercept"])
            + np.einsum(
                "tcp,p->tc", x, sample["beta"],
                optimize=True,
            )
            + effects[None, :]
        )

        mean_i = np.exp(
            np.clip(log_mean, -12.0, 12.0)
        )

        shape_i = float(sample["shape"])

        positive_mean += mean_i / n_draws

        # P(Y > 1 mm | Y > 0), Gamma survival function.
        survival += gammaincc(
            shape_i, shape_i / mean_i
        ) / n_draws

    return positive_mean, survival


def main():
    val = load(
        "val", horizon=6, stride=6
    )

    county_ids = np.asarray(val["county_id"])
    actual = np.asarray(
        val["y_total"], dtype=np.float64
    )
    actual_occ = np.asarray(val["y_occ"])

    raw_wet = extract_wet(val)
    raw_gamma = extract_gamma(val)

    eigval, eigvec = load_graph()

    # Reuse an existing validated file for origin/county row order.
    template_path = (
        PRED
        / "bayes_hier-ind-svi500__H6__val__s0.parquet"
    )

    template = pd.read_parquet(template_path)

    if len(template) != actual.size:
        raise ValueError("Validation template length mismatch")

    if not np.allclose(
        template["y_total"].to_numpy(),
        actual.ravel(),
        atol=1e-6,
        rtol=1e-5,
    ):
        raise ValueError("Validation targets are misaligned")

    if not np.array_equal(
        template["y_occ"].to_numpy(),
        actual_occ.ravel(),
    ):
        raise ValueError("Occurrence targets are misaligned")

    expected_ids = np.tile(
        county_ids.astype(str), actual.shape[0]
    )

    if not np.array_equal(
        template["county_id"].astype(str).to_numpy(),
        expected_ids,
    ):
        raise ValueError("County IDs are misaligned")

    for variant in ("ind", "bym"):
        spatial = variant == "bym"

        wet = read_npz(
            CKPT / f"wet_region_{variant}_H6_svi500.npz"
        )

        gamma = read_npz(
            CKPT / f"gamma_region_{variant}_H6_svi500.npz"
        )

        check_counties(wet, county_ids)
        check_counties(gamma, county_ids)

        if not np.array_equal(
            wet["region_idx"], gamma["region_idx"]
        ):
            raise ValueError(
                "Wet/Gamma NOAA region mappings disagree"
            )

        x_wet = standardized_features(raw_wet, wet)
        x_gamma = standardized_features(raw_gamma, gamma)

        p_wet = predict_wet(
            x_wet, wet, spatial, eigval, eigvec
        )

        positive_mean, survival = predict_gamma(
            x_gamma, gamma, spatial, eigval, eigvec
        )

        # Separately fitted posteriors are combined as a
        # two-stage Bayesian hurdle predictive approximation.
        mu_total = p_wet * positive_mean
        p_occ = p_wet * survival

        if not (
            np.isfinite(mu_total).all()
            and np.isfinite(p_occ).all()
        ):
            raise ValueError("Non-finite predictions")

        if np.any(mu_total < 0):
            raise ValueError("Negative rainfall prediction")

        if np.any((p_occ < 0) | (p_occ > 1)):
            raise ValueError("Invalid occurrence probability")

        result = template.copy()
        result["mu_total"] = mu_total.ravel()
        result["p_occ"] = p_occ.ravel()

        path = PRED / (
            f"bayes_region-{variant}-svi500"
            f"__H6__val__s0.parquet"
        )

        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite: {path}"
            )

        result.to_parquet(path, index=False)

        county_rmse = np.sqrt(
            np.mean(
                (mu_total - actual) ** 2,
                axis=0,
            )
        )

        brier = np.mean(
            (p_occ - actual_occ) ** 2
        )

        print(f"\n=== REGION {variant.upper()} ===")
        print("Saved:", path)
        print("Macro RMSE:", county_rmse.mean())
        print("Pooled Brier (diagnostic):", brier)
        print("Predicted rain mean:", mu_total.mean())
        print("Actual rain mean:", actual.mean())
        print("Predicted P(Y>1):", p_occ.mean())
        print("Actual P(Y>1):", actual_occ.mean())

    print("\nRegion Hurdle prediction completed!")


if __name__ == "__main__":
    main()
