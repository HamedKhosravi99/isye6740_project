"""Two-stage hierarchical Bayesian model with NOAA region effects."""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

from numpyro.infer import SVI, Trace_ELBO, Predictive
from numpyro.infer.autoguide import AutoNormal
from numpyro.infer.initialization import init_to_value
from numpyro.optim import ClippedAdam

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load
from Catherine_Task_E.diagnose_numpyro_bym_wet import (
    extract_features as extract_wet,
    load_graph,
)
from Catherine_Task_E.diagnose_numpyro_gamma import (
    extract_features as extract_gamma,
)


CKPT = ROOT / "Catherine_Task_E/checkpoints"


def region_mapping(county_ids):
    """Map county FIPS codes to zero-based NOAA division indices."""
    path = ROOT / "data/spatial/regions_noaa.json"

    with path.open() as file:
        mapping = json.load(file)

    division_of = mapping["division_of"]
    names = mapping["names"]

    indices = []

    for county in county_ids:
        # County IDs may be strings or integer FIPS codes.
        fips = str(int(county))

        if fips not in division_of:
            raise ValueError(f"Missing NOAA division for {fips}")

        indices.append(int(division_of[fips]) - 1)

    indices = np.asarray(indices, dtype=np.int32)

    if len(indices) != 159:
        raise ValueError("Expected exactly 159 counties")

    if set(indices.tolist()) != set(range(9)):
        raise ValueError("Expected all nine NOAA divisions")

    print("NOAA divisions:")
    for g, name in enumerate(names):
        print(
            f"  {g + 1}: {name}: "
            f"{np.sum(indices == g)} counties",
            flush=True,
        )

    return indices


def make_model(part, spatial, region_idx, eigval, eigvec):
    """Hierarchical occurrence or Gamma amount regression."""
    region_idx = jnp.asarray(region_idx, dtype=jnp.int32)
    eigval = jnp.asarray(eigval)
    eigvec = jnp.asarray(eigvec)

    def model(x, county, y, likelihood_scale):
        p = x.shape[-1]

        intercept = numpyro.sample(
            "intercept", dist.Normal(0.0, 3.0)
        )

        beta = numpyro.sample(
            "beta",
            dist.Normal(0.0, 2.0).expand([p]).to_event(1),
        )

        # New region-level hierarchical component.
        sigma_region = numpyro.sample(
            "sigma_region", dist.HalfNormal(0.3)
        )

        z_region = numpyro.sample(
            "z_region",
            dist.Normal(0.0, 1.0).expand([9]).to_event(1),
        )

        region_effect = sigma_region * (
            z_region - jnp.mean(z_region)
        )

        # Existing county-level hierarchical component.
        tau = numpyro.sample(
            "tau", dist.HalfNormal(0.3)
        )

        z_ind = numpyro.sample(
            "z_ind",
            dist.Normal(0.0, 1.0).expand([159]).to_event(1),
        )

        independent = z_ind - jnp.mean(z_ind)

        if spatial:
            rho = numpyro.sample(
                "rho", dist.Beta(2.0, 2.0)
            )

            mixing = numpyro.sample(
                "mixing", dist.Beta(2.0, 2.0)
            )

            z_spatial = numpyro.sample(
                "z_spatial",
                dist.Normal(0.0, 1.0)
                .expand([159]).to_event(1),
            )

            spectral_var = 1.0 / (
                1.0 - rho * eigval
            )

            correlated = eigvec @ (
                z_spatial * jnp.sqrt(spectral_var)
            )

            correlated = correlated / jnp.sqrt(
                jnp.mean(spectral_var)
            )

            correlated = (
                correlated - jnp.mean(correlated)
            )

            county_effect = tau * (
                jnp.sqrt(1.0 - mixing) * independent
                + jnp.sqrt(mixing) * correlated
            )
        else:
            county_effect = tau * independent

        # Both hierarchy levels contribute to each county.
        total_effect = (
            region_effect[region_idx] + county_effect
        )

        linear_predictor = (
            intercept + x @ beta + total_effect[county]
        )

        if part == "wet":
            logp = dist.Bernoulli(
                logits=linear_predictor
            ).log_prob(y)

        elif part == "gamma":
            shape = numpyro.sample(
                "shape", dist.LogNormal(-1.5, 1.0)
            )

            mean = jnp.exp(
                jnp.clip(linear_predictor, -12.0, 12.0)
            )

            logp = dist.Gamma(
                concentration=shape,
                rate=shape / mean,
            ).log_prob(y)

        else:
            raise ValueError(part)

        numpyro.factor(
            "observations",
            likelihood_scale * jnp.sum(logp),
        )

    return model


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--part", choices=["wet", "gamma"], required=True
    )
    parser.add_argument(
        "--variant", choices=["ind", "bym"], required=True
    )
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--batch-size", type=int, default=None)

    args = parser.parse_args()

    if args.steps < 1 or args.draws < 1:
        parser.error("steps and draws must be positive")

    if args.batch_size is None:
        args.batch_size = (
            64 if args.part == "wet" else 2048
        )

    if args.batch_size < 1:
        parser.error("batch-size must be positive")

    train = load("train", horizon=6, stride=6)

    counties = np.asarray(train["county_id"])
    region_idx = region_mapping(counties)

    if args.part == "wet":
        base_path = CKPT / (
            f"wet_{args.variant}_H6_svi500.npz"
        )
        feature_function = extract_wet
    else:
        base_path = CKPT / (
            f"gamma_hier_{args.variant}_H6_svi500.npz"
        )
        feature_function = extract_gamma

    with np.load(base_path) as base:
        if not np.array_equal(
            np.asarray(base["county_id"]), counties
        ):
            raise ValueError(
                "Base checkpoint county order mismatch"
            )

        feature_mean = base["feature_mean"].copy()
        feature_sd = base["feature_sd"].copy()

        initial_intercept = float(
            base["intercept"].mean()
        )
        initial_beta = base["beta"].mean(axis=0)

        initial_tau = float(base["tau"].mean())

        if args.part == "gamma":
            initial_shape = float(
                base["shape"].mean()
            )

    x = feature_function(train)

    x = (
        (x - feature_mean) / feature_sd
    ).astype(np.float32)

    rainfall = np.asarray(
        train["y_total"], dtype=np.float32
    )

    n_times, n_counties = rainfall.shape

    if x.shape != (n_times, n_counties, 24):
        raise ValueError(
            f"Unexpected feature shape: {x.shape}"
        )

    if args.part == "wet":
        # Each batch contains entire county grids at sampled times.
        y = (rainfall > 0).astype(np.float32)
        county = np.arange(
            n_counties, dtype=np.int32
        )
        n_rows = n_times

    else:
        # Gamma likelihood uses only positive rainfall.
        positive = rainfall.ravel() > 0

        x = x.reshape(-1, x.shape[-1])[positive]
        y = rainfall.ravel()[positive]

        county = np.tile(
            np.arange(n_counties, dtype=np.int32),
            n_times,
        )[positive]

        n_rows = len(y)

    if args.batch_size > n_rows:
        parser.error(
            "batch-size exceeds training sample count"
        )

    print("Part:", args.part, flush=True)
    print("Variant:", args.variant, flush=True)
    print("Training units:", n_rows, flush=True)
    print("Batch size:", args.batch_size, flush=True)
    print("Base checkpoint:", base_path, flush=True)

    eigval, eigvec = load_graph()

    model = make_model(
        args.part,
        args.variant == "bym",
        region_idx,
        eigval,
        eigvec,
    )

    init_values = {
        "intercept": jnp.asarray(initial_intercept),
        "beta": jnp.asarray(initial_beta),
        "sigma_region": jnp.asarray(0.05),
        "z_region": jnp.zeros(9),
        "tau": jnp.asarray(
            np.clip(initial_tau, 0.01, 0.3)
        ),
        "z_ind": jnp.zeros(159),
    }

    if args.part == "gamma":
        init_values["shape"] = jnp.asarray(initial_shape)

    if args.variant == "bym":
        init_values.update({
            "rho": jnp.asarray(0.5),
            "mixing": jnp.asarray(0.3),
            "z_spatial": jnp.zeros(159),
        })

    guide = AutoNormal(
        model,
        init_loc_fn=init_to_value(values=init_values),
        init_scale=0.005,
    )

    svi = SVI(
        model,
        guide,
        ClippedAdam(step_size=args.lr),
        Trace_ELBO(),
    )

    batch_size = args.batch_size
    scale = float(n_rows / batch_size)

    if args.part == "wet":
        first_x = x[:batch_size]
        first_county = county
        first_y = y[:batch_size]
    else:
        first_x = x[:batch_size]
        first_county = county[:batch_size]
        first_y = y[:batch_size]

    state = svi.init(
        jax.random.PRNGKey(42),
        jnp.asarray(first_x),
        jnp.asarray(first_county),
        jnp.asarray(first_y),
        scale,
    )

    rng = np.random.default_rng(42)

    for step in range(1, args.steps + 1):
        idx = rng.integers(
            0, n_rows, size=batch_size
        )

        if args.part == "wet":
            batch_county = county
        else:
            batch_county = county[idx]

        state, loss = svi.update(
            state,
            jnp.asarray(x[idx]),
            jnp.asarray(batch_county),
            jnp.asarray(y[idx]),
            scale,
        )

        if step == 1 or step % 50 == 0:
            loss_value = float(loss)

            if not np.isfinite(loss_value):
                raise FloatingPointError(
                    "Non-finite SVI loss"
                )

            print(
                f"Step {step}/{args.steps} "
                f"loss={loss_value:.3f}",
                flush=True,
            )

    params = svi.get_params(state)

    posterior = Predictive(
        guide,
        params=params,
        num_samples=args.draws,
    )(
        jax.random.PRNGKey(123),
        jnp.asarray(first_x),
        jnp.asarray(first_county),
        jnp.asarray(first_y),
        scale,
    )

    draws = {
        key: np.asarray(value)
        for key, value in posterior.items()
    }

    output = CKPT / (
        f"{args.part}_region_{args.variant}"
        f"_H6_svi{args.steps}.npz"
    )

    if output.exists():
        raise FileExistsError(output)

    np.savez_compressed(
        output,
        **draws,
        feature_mean=feature_mean,
        feature_sd=feature_sd,
        county_id=counties,
        region_idx=region_idx,
    )

    print("\nSaved:", output, flush=True)
    print(
        "sigma_region mean:",
        float(draws["sigma_region"].mean()),
        flush=True,
    )
    print(
        "tau mean:",
        float(draws["tau"].mean()),
        flush=True,
    )

    if args.variant == "bym":
        print(
            "rho mean:",
            float(draws["rho"].mean()),
            flush=True,
        )
        print(
            "mixing mean:",
            float(draws["mixing"].mean()),
            flush=True,
        )

    print("Training completed.", flush=True)


if __name__ == "__main__":
    main()
