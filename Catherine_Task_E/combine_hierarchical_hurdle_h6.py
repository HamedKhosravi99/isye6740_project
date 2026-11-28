import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, gammaincc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load
from Catherine_Task_E.diagnose_numpyro_gamma import extract_features
from Catherine_Task_E.diagnose_numpyro_bym_wet import (
    load_graph,
    reconstruct_effect,
)


def load_checkpoint(path):
    """Load posterior samples without keeping the NPZ file open."""
    with np.load(path) as source:
        return {key: source[key].copy() for key in source.files}


def standardize(raw_x, checkpoint):
    """Use training-only normalization stored with each model."""
    return (
        (raw_x - checkpoint["feature_mean"])
        / checkpoint["feature_sd"]
    ).astype(np.float64)


def predict_occurrence(x, samples, spatial, eigval, eigvec):
    """Predict P(Y > 0) using the hierarchical occurrence model."""
    n_draws = len(samples["intercept"])
    probabilities = np.zeros(x.shape[:2], dtype=np.float64)

    for i in range(n_draws):
        sample = {
            key: value[i]
            for key, value in samples.items()
            if key not in {
                "feature_mean", "feature_sd", "county_id"
            }
        }

        county_effect = reconstruct_effect(
            sample, spatial, eigval, eigvec
        )

        logits = (
            float(sample["intercept"])
            + np.einsum(
                "tcp,p->tc",
                x,
                sample["beta"],
                optimize=True,
            )
            + county_effect[None, :]
        )

        probabilities += expit(logits) / n_draws

    return probabilities


def predict_amount(x, samples, spatial, eigval, eigvec):
    """Predict E[Y | Y > 0] and Gamma P(Y > 1 | Y > 0)."""
    n_draws = len(samples["intercept"])

    conditional_mean = np.zeros(
        x.shape[:2], dtype=np.float64
    )
    survival_over_1 = np.zeros(
        x.shape[:2], dtype=np.float64
    )

    for i in range(n_draws):
        sample = {
            key: value[i]
            for key, value in samples.items()
            if key not in {
                "feature_mean", "feature_sd", "county_id"
            }
        }

        county_effect = reconstruct_effect(
            sample, spatial, eigval, eigvec
        )

        log_mean = (
            float(sample["intercept"])
            + np.einsum(
                "tcp,p->tc",
                x,
                sample["beta"],
                optimize=True,
            )
            + county_effect[None, :]
        )

        mean_i = np.exp(
            np.clip(log_mean, -12.0, 12.0)
        )

        shape_i = float(sample["shape"])

        conditional_mean += mean_i / n_draws

        survival_over_1 += gammaincc(
            shape_i,
            shape_i / mean_i,
        ) / n_draws

    return conditional_mean, survival_over_1


def main():
    val = load("val", horizon=6, stride=6)
    raw_x = extract_features(val)

    counties = np.asarray(val["county_id"])
    actual = np.asarray(val["y_total"], dtype=np.float64)
    actual_occ = np.asarray(val["y_occ"])

    ckpt_dir = ROOT / "Catherine_Task_E/checkpoints"
    pred_dir = ROOT / "results/preds"
    pred_dir.mkdir(parents=True, exist_ok=True)

    eigval, eigvec = load_graph()

    # Existing validated prediction provides the timestamp layout.
    template = pd.read_parquet(
        pred_dir
        / "bayes_twostage-ind-svi500__H6__val__s0.parquet"
    )

    expected_rows = actual.size

    if len(template) != expected_rows:
        raise ValueError("Template length mismatch")

    if not np.allclose(
        template["y_total"].to_numpy(),
        actual.ravel(),
        atol=1e-6,
        rtol=1e-5,
    ):
        raise ValueError("Template target order mismatch")

    if not np.array_equal(
        template["y_occ"].to_numpy(),
        actual_occ.ravel(),
    ):
        raise ValueError("Template occurrence mismatch")

    expected_counties = np.tile(
        counties.astype(str), actual.shape[0]
    )

    if not np.array_equal(
        template["county_id"].astype(str).to_numpy(),
        expected_counties,
    ):
        raise ValueError("Template county ordering mismatch")

    for variant in ["ind", "bym"]:
        spatial = variant == "bym"

        wet = load_checkpoint(
            ckpt_dir / f"wet_{variant}_H6_svi500.npz"
        )

        gamma = load_checkpoint(
            ckpt_dir
            / f"gamma_hier_{variant}_H6_svi500.npz"
        )

        for name, checkpoint in [
            ("wet", wet),
            ("gamma", gamma),
        ]:
            if not np.array_equal(
                checkpoint["county_id"], counties
            ):
                raise ValueError(
                    f"{variant} {name}: county order mismatch"
                )

        x_wet = standardize(raw_x, wet)
        x_gamma = standardize(raw_x, gamma)

        p_wet = predict_occurrence(
            x_wet, wet, spatial, eigval, eigvec
        )

        positive_mean, gamma_survival = predict_amount(
            x_gamma, gamma, spatial, eigval, eigvec
        )

        # Combine separately fitted posterior predictive means.
        mu_total = p_wet * positive_mean

        # Project occurrence is defined as total rain > 1 mm.
        p_occ = p_wet * gamma_survival

        if not (
            np.isfinite(mu_total).all()
            and np.isfinite(p_occ).all()
        ):
            raise ValueError(f"{variant}: non-finite predictions")

        if np.any(mu_total < 0):
            raise ValueError(f"{variant}: negative precipitation")

        if np.any((p_occ < 0) | (p_occ > 1)):
            raise ValueError(f"{variant}: invalid probability")

        prediction = template.copy()
        prediction["mu_total"] = mu_total.ravel()
        prediction["p_occ"] = p_occ.ravel()

        path = pred_dir / (
            f"bayes_hier-{variant}-svi500__H6__val__s0.parquet"
        )
        prediction.to_parquet(path, index=False)

        county_rmse = np.sqrt(
            np.mean((actual - mu_total) ** 2, axis=0)
        )
        macro_rmse = float(county_rmse.mean())

        pooled_brier = float(
            np.mean((p_occ - actual_occ) ** 2)
        )

        print(f"\n=== HIERARCHICAL {variant.upper()} ===")
        print("Saved:", path)
        print("Macro RMSE:", macro_rmse)
        print("Pooled Brier:", pooled_brier)
        print("Actual rainfall mean:", float(actual.mean()))
        print("Predicted rainfall mean:", float(mu_total.mean()))
        print(
            "Actual P(Y > 1):",
            float(actual_occ.mean()),
        )
        print(
            "Predicted P(Y > 1):",
            float(p_occ.mean()),
        )

    print("\nHierarchical Hurdle H6 completed!")


if __name__ == "__main__":
    main()
