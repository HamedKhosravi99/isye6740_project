import argparse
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
from Catherine_Task_E.diagnose_numpyro_gamma import extract_features
from Catherine_Task_E.diagnose_numpyro_bym_wet import (
    load_graph,
    reconstruct_effect,
)


def make_model(spatial, eigval, eigvec):
    """Gamma regression with hierarchical county effects."""
    eigenvalues = jnp.asarray(eigval)
    eigenvectors = jnp.asarray(eigvec)

    def model(x, county, y, scale):
        n_features = x.shape[-1]
        n_counties = 159

        intercept = numpyro.sample(
            "intercept", dist.Normal(0.0, 3.0)
        )

        beta = numpyro.sample(
            "beta",
            dist.Normal(0.0, 2.0)
            .expand([n_features]).to_event(1),
        )

        shape = numpyro.sample(
            "shape", dist.LogNormal(-1.5, 1.0)
        )

        tau = numpyro.sample(
            "tau", dist.HalfNormal(0.3)
        )

        z_ind = numpyro.sample(
            "z_ind",
            dist.Normal(0.0, 1.0)
            .expand([n_counties]).to_event(1),
        )

        ind = z_ind - jnp.mean(z_ind)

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
                .expand([n_counties]).to_event(1),
            )

            spectral_variance = (
                1.0 / (1.0 - rho * eigenvalues)
            )

            correlated = eigenvectors @ (
                z_spatial * jnp.sqrt(spectral_variance)
            )

            correlated = correlated / jnp.sqrt(
                jnp.mean(spectral_variance)
            )
            correlated = (
                correlated - jnp.mean(correlated)
            )

            county_effect = tau * (
                jnp.sqrt(1.0 - mixing) * ind
                + jnp.sqrt(mixing) * correlated
            )
        else:
            county_effect = tau * ind

        log_mean = (
            intercept
            + x @ beta
            + county_effect[county]
        )

        mean_amount = jnp.exp(
            jnp.clip(log_mean, -12.0, 12.0)
        )

        logp = dist.Gamma(
            concentration=shape,
            rate=shape / mean_amount,
        ).log_prob(y)

        numpyro.factor(
            "observations",
            scale * jnp.sum(logp),
        )

    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.0005)
    args = parser.parse_args()

    if min(args.steps, args.batch_size, args.draws) < 1:
        parser.error("steps, batch-size and draws must be positive")

    train = load("train", horizon=6, stride=6)
    val = load("val", horizon=6, stride=6)

    if not np.array_equal(
        train["county_id"], val["county_id"]
    ):
        raise ValueError("County order mismatch")

    checkpoint_dir = ROOT / "Catherine_Task_E/checkpoints"

    with np.load(
        checkpoint_dir / "gamma_H6_svi500.npz"
    ) as saved:
        base_intercept = float(
            saved["intercept"].mean()
        )
        base_beta = saved["beta"].mean(axis=0)
        base_shape = float(saved["shape"].mean())
        feature_mean = saved["feature_mean"].copy()
        feature_sd = saved["feature_sd"].copy()

        if not np.array_equal(
            saved["county_id"], train["county_id"]
        ):
            raise ValueError("Saved Gamma county order mismatch")

    x_train = extract_features(train)
    x_val = extract_features(val)

    x_train = (
        (x_train - feature_mean) / feature_sd
    ).astype(np.float32)

    x_val = (
        (x_val - feature_mean) / feature_sd
    ).astype(np.float32)

    y_train = np.asarray(
        train["y_total"], dtype=np.float32
    )
    y_val = np.asarray(
        val["y_total"], dtype=np.float32
    )

    n_times, n_counties = y_train.shape

    # Positive rainfall is the Gamma likelihood target.
    wet = y_train.ravel() > 0

    x_positive = x_train.reshape(
        -1, x_train.shape[-1]
    )[wet]

    y_positive = y_train.ravel()[wet]

    county_indices = np.tile(
        np.arange(n_counties, dtype=np.int32),
        n_times,
    )[wet]

    print("Positive training rows:", len(y_positive))
    print("Positive validation rows:", int((y_val > 0).sum()))

    if args.batch_size > len(y_positive):
        parser.error("Batch size exceeds positive training rows")

    eigval, eigvec = load_graph()

    for variant in ["ind", "bym"]:
        spatial = variant == "bym"

        model = make_model(
            spatial, eigval, eigvec
        )

        init_values = {
            "intercept": jnp.asarray(
                base_intercept, dtype=jnp.float32
            ),
            "beta": jnp.asarray(
                base_beta, dtype=jnp.float32
            ),
            "shape": jnp.asarray(
                base_shape, dtype=jnp.float32
            ),
            "tau": jnp.asarray(
                0.1, dtype=jnp.float32
            ),
            "z_ind": jnp.zeros(
                n_counties, dtype=jnp.float32
            ),
        }

        if spatial:
            init_values.update({
                "rho": jnp.asarray(0.5),
                "mixing": jnp.asarray(0.3),
                "z_spatial": jnp.zeros(
                    n_counties, dtype=jnp.float32
                ),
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
            loss=Trace_ELBO(),
        )

        scale = float(
            len(y_positive) / args.batch_size
        )

        state = svi.init(
            jax.random.PRNGKey(42),
            jnp.asarray(x_positive[:args.batch_size]),
            jnp.asarray(
                county_indices[:args.batch_size]
            ),
            jnp.asarray(y_positive[:args.batch_size]),
            scale,
        )

        rng = np.random.default_rng(42)

        print(
            f"\n=== Training hierarchical Gamma "
            f"{variant.upper()} ===",
            flush=True,
        )

        for step in range(1, args.steps + 1):
            idx = rng.integers(
                0, len(y_positive),
                size=args.batch_size,
            )

            state, loss = svi.update(
                state,
                jnp.asarray(x_positive[idx]),
                jnp.asarray(county_indices[idx]),
                jnp.asarray(y_positive[idx]),
                scale,
            )

            if step == 1 or step % 50 == 0:
                loss_value = float(loss)

                print(
                    f"{variant}: step {step}/{args.steps} "
                    f"loss={loss_value:.3f}",
                    flush=True,
                )

                if not np.isfinite(loss_value):
                    raise FloatingPointError(
                        "Non-finite SVI loss"
                    )

        params = svi.get_params(state)

        posterior = Predictive(
            guide,
            params=params,
            num_samples=args.draws,
        )(
            jax.random.PRNGKey(123),
            jnp.asarray(x_positive[:args.batch_size]),
            jnp.asarray(
                county_indices[:args.batch_size]
            ),
            jnp.asarray(y_positive[:args.batch_size]),
            scale,
        )

        draws = {
            name: np.asarray(value)
            for name, value in posterior.items()
        }

        path = checkpoint_dir / (
            f"gamma_hier_{variant}_H6_svi{args.steps}.npz"
        )

        np.savez_compressed(
            path,
            **draws,
            feature_mean=feature_mean,
            feature_sd=feature_sd,
            county_id=np.asarray(train["county_id"]),
        )

        print("Saved posterior:", path, flush=True)

        # Evaluate conditional positive-rainfall predictions.
        positive_mask = y_val > 0
        predicted = np.zeros(
            y_val.shape, dtype=np.float64
        )

        effect_sds = []

        for i in range(args.draws):
            sample = {
                key: value[i]
                for key, value in draws.items()
            }

            effect = reconstruct_effect(
                sample, spatial, eigval, eigvec
            )
            effect_sds.append(effect.std())

            log_mean = (
                float(sample["intercept"])
                + np.einsum(
                    "tcp,p->tc",
                    x_val,
                    sample["beta"],
                    optimize=True,
                )
                + effect[None, :]
            )

            predicted += (
                np.exp(np.clip(log_mean, -12, 12))
                / args.draws
            )

        errors = (
            y_val[positive_mask]
            - predicted[positive_mask]
        )

        print(
            "Positive RMSE:",
            float(np.sqrt(np.mean(errors ** 2))),
            flush=True,
        )
        print(
            "Positive MAE:",
            float(np.mean(np.abs(errors))),
            flush=True,
        )
        print(
            "Predicted positive mean:",
            float(predicted[positive_mask].mean()),
            flush=True,
        )
        print(
            "Posterior tau mean:",
            float(draws["tau"].mean()),
            flush=True,
        )
        print(
            "County effect SD:",
            float(np.mean(effect_sds)),
            flush=True,
        )

        if spatial:
            print(
                "Posterior rho mean:",
                float(draws["rho"].mean()),
                flush=True,
            )
            print(
                "Posterior mixing mean:",
                float(draws["mixing"].mean()),
                flush=True,
            )

    print(
        "\nHierarchical Gamma H6 training completed!",
        flush=True,
    )


if __name__ == "__main__":
    main()
